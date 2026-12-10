"""Segment-Checkpointed Multi-Head IEEE FP32 CUDA C++ Kernels for v1.21 Snap + Algebra.

Strict Governance:
  * Strict IEEE FP32 (allow_tf32=False, zero fast-math flags or intrinsics).
  * NVRTC runtime CUBIN compilation targeting current GPU arch (sm_86 / sm_120 / etc.).
  * Multi-head gridDim.x = B * H_cab with <= 32 KB bwd smem for C=16, n_iters=1.
  * Direct Congruent Precision Decay (use_congruent_decay), Rational Cayley Schur
    Planes (use_cayley_schur), and Precision-Coupled Josephson Phase Crystallization
    (use_josephson_snap), plus exact v1.20 parity when all three are disabled.
  * Zero cross-block atomicAdd; deterministic float64 -> float32 reduction -> 0.0 repeat diff.
  * 4 B placeholder ckpt_buf under torch.no_grad().
"""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"

import ctypes
import hashlib
import json
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

D_STATE = 32
K_STAGES = 8
K_CAB = 8
D_KV = 32
MAX_M_KV = 16
XATTN_D = 16

_CPP_EXT: Any = None
_MOD_CACHE: dict[tuple[str, str], dict[str, int]] = {}


def enforce_strict_fp32() -> None:
    """Enforce strict IEEE FP32 across CUDA matmul and cuDNN convolutions."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


# ==============================================================================
# Real-Schur Skew Decomposition & Pure-PyTorch Mathematical References
# ==============================================================================


def _real_schur_skew(g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Compute exact real Schur decomposition G = Z B Z^T for skew-symmetric 32x32 G."""
    import scipy.linalg

    g64 = g.detach().double().cpu().numpy()
    g64 = 0.5 * (g64 - g64.T)
    d = g64.shape[0]
    t_mat, z_mat = scipy.linalg.schur(g64, output="real")
    i = 0
    blocks: list[tuple[int, float | None]] = []
    while i < d:
        if i + 1 < d and abs(t_mat[i + 1, i]) > 1e-14:
            blocks.append((i, 0.5 * (t_mat[i, i + 1] - t_mat[i + 1, i])))
            i += 2
        else:
            blocks.append((i, None))
            i += 1
    z_cols: list[np.ndarray] = []
    ws: list[float] = []
    pending: list[int] = []
    for start, wv in blocks:
        if wv is None:
            pending.append(start)
            if len(pending) == 2:
                z_cols += [z_mat[:, pending[0]], z_mat[:, pending[1]]]
                ws.append(0.0)
                pending = []
        else:
            z_cols += [z_mat[:, start], z_mat[:, start + 1]]
            ws.append(float(wv))
    assert not pending, "odd number of zero eigenvalues in root generator"
    z_new = np.stack(z_cols, axis=1)
    w = np.asarray(ws, dtype=np.float64)
    blk = np.zeros((d, d), dtype=np.float64)
    for j, wv in enumerate(w):
        blk[2 * j, 2 * j + 1] = wv
        blk[2 * j + 1, 2 * j] = -wv
    resid = float(np.max(np.abs(z_new @ blk @ z_new.T - g64)))
    return torch.from_numpy(z_new), torch.from_numpy(w), resid


def build_schur_buffers(g_roots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build non-diff Schur buffers for [4,32,32] or [H,4,32,32] g_roots."""
    dev = g_roots.device
    if g_roots.dim() == 3:
        zs, ws = [], []
        for j in range(4):
            z, w, _ = _real_schur_skew(g_roots[j])
            zs.append(z)
            ws.append(w)
        z64 = torch.stack(zs, dim=0)
        w64 = torch.stack(ws, dim=0)
        return (
            z64.to(device=dev, dtype=torch.float32).contiguous(),
            w64.to(device=dev, dtype=torch.float32).contiguous(),
        )
    assert g_roots.dim() == 4 and g_roots.shape[1] == 4
    h_cab = g_roots.shape[0]
    zh, wh = [], []
    for h in range(h_cab):
        zs, ws = [], []
        for j in range(4):
            z, w, _ = _real_schur_skew(g_roots[h, j])
            zs.append(z)
            ws.append(w)
        zh.append(torch.stack(zs, dim=0))
        wh.append(torch.stack(ws, dim=0))
    z64 = torch.stack(zh, dim=0)
    w64 = torch.stack(wh, dim=0)
    return (
        z64.to(device=dev, dtype=torch.float32).contiguous(),
        w64.to(device=dev, dtype=torch.float32).contiguous(),
    )


def _ref_torus_generators(torus_theta: torch.Tensor) -> torch.Tensor:
    g = torch.zeros(4, D_STATE, D_STATE, device=torus_theta.device, dtype=torus_theta.dtype)
    for k in range(4):
        for p in range(4):
            idx = 2 * (4 * k + p)
            w = torus_theta[k, 4 * k + p]
            g[k, idx, idx + 1] = -w
            g[k, idx + 1, idx] = w
    return g


def _ref_monoid_step(
    v0: torch.Tensor,
    alpha: torch.Tensor,
    erase_logit: torch.Tensor,
    p_anc: torch.Tensor,
    m: torch.Tensor,
    torus_theta: torch.Tensor,
    g_roots: torch.Tensor,
    w_xattn_q: torch.Tensor,
    w_xattn_k: torch.Tensor,
    w_xattn_v: torch.Tensor,
    gamma_attn: torch.Tensor,
    eta_crys: torch.Tensor | None = None,
    lam_cur: torch.Tensor | None = None,
    c_cb: torch.Tensor | None = None,
    p_cb: torch.Tensor | None = None,
    phi: torch.Tensor | None = None,
    psi: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    mu_slots: torch.Tensor | None = None,
    use_u1_sinks: bool = True,
    use_mid_xattn: bool = True,
    use_bilinear_coupling: bool = False,
    use_cayley_schur: bool = True,
    use_josephson_snap: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP64-internal reference for the 8-stage affine monoid + snap + XAttn."""
    b = v0.shape[0]
    dev, out_dt = v0.device, v0.dtype
    dt = torch.float64
    v0 = v0.to(dtype=dt)
    alpha = alpha.to(dtype=dt)
    erase_logit = erase_logit.to(dtype=dt)
    p_anc = p_anc.to(dtype=dt)
    m = m.to(dtype=dt)
    torus_theta = torus_theta.to(dtype=dt)
    g_roots = g_roots.to(dtype=dt)
    w_xattn_q = w_xattn_q.to(dtype=dt)
    w_xattn_k = w_xattn_k.to(dtype=dt)
    w_xattn_v = w_xattn_v.to(dtype=dt)
    gamma_attn = gamma_attn.to(dtype=dt)
    if eta_crys is not None:
        eta_crys = eta_crys.to(dtype=dt)
    if lam_cur is not None:
        lam_cur = lam_cur.to(dtype=dt)
    if c_cb is not None:
        c_cb = c_cb.to(dtype=dt)
    if p_cb is not None:
        p_cb = p_cb.to(dtype=dt)
    if phi is not None:
        phi = phi.to(dtype=dt)
    if psi is not None:
        psi = psi.to(dtype=dt)
    if beta is not None:
        beta = beta.to(dtype=dt)
    if mu_slots is not None:
        mu_slots = mu_slots.to(dtype=dt)

    gens = torch.cat([_ref_torus_generators(torus_theta), g_roots], dim=0)
    beta_v = torch.ones((b, 1), device=dev, dtype=dt) if beta is None else beta.view(b, 1)

    if use_bilinear_coupling:
        assert phi is not None and psi is not None
        theta_raw = beta_v * torch.bmm(phi, m.unsqueeze(-1)).squeeze(-1)
        sig_e = torch.sigmoid(erase_logit + torch.bmm(psi, m.unsqueeze(-1)).squeeze(-1))
        erase_eff = beta_v * sig_e
    else:
        theta_raw = beta_v * alpha * m
        sig_e = torch.sigmoid(erase_logit)
        erase_eff = beta_v * sig_e

    theta_eff_cols = []
    jac_factors = []
    for k in range(K_STAGES):
        th_k = theta_raw[:, k]
        if k < 4 and use_josephson_snap:
            lam_kk = lam_cur[:, k, k] if lam_cur is not None else torch.full((b,), 0.3, device=dev, dtype=dt)
            eta_k = (
                eta_crys[k].view(1).expand(b)
                if (eta_crys is not None and eta_crys.dim() == 1)
                else (eta_crys[:, k] if eta_crys is not None else torch.zeros((b,), device=dev, dtype=dt))
            )
            s_eta = 0.5 * (1.0 + eta_k * torch.rsqrt(1.0 + eta_k * eta_k))
            kappa_ek = 0.95 * s_eta * (lam_kk / (1.0 + lam_kk))
            arg8 = 8.0 * th_k
            th_crys = th_k - (kappa_ek / 8.0) * torch.sin(arg8)
            jf = 1.0 - kappa_ek * torch.cos(arg8)
            theta_eff_cols.append(th_crys)
            jac_factors.append(jf)
        else:
            theta_eff_cols.append(th_k)
            jac_factors.append(torch.ones((b,), device=dev, dtype=dt))
    theta = torch.stack(theta_eff_cols, dim=1)

    th_m = torch.tanh(m)
    dth_dm = 1.0 - th_m * th_m
    if use_u1_sinks:
        assert c_cb is not None and p_cb is not None
        p_eff = p_anc + 0.5 * th_m.unsqueeze(-1) * p_cb
        dp_dm = 0.5 * dth_dm.unsqueeze(-1) * p_cb
        sig_cb = torch.sigmoid(c_cb + (p_eff * p_cb).sum(dim=-1) / 8.0)
        dsig_dp_dot = sig_cb * (1.0 - sig_cb) * (p_cb * dp_dm).sum(dim=-1) / 8.0
        gate_base = 0.25 * sig_cb + 0.75 * (th_m * th_m)
        dgate_dm = 0.25 * dsig_dp_dot + 1.5 * th_m * dth_dm
    else:
        p_eff = p_anc
        dp_dm = torch.zeros_like(p_anc)
        gate_base = th_m * th_m
        dgate_dm = 2.0 * th_m * dth_dm

    rho_eff = erase_eff * gate_base
    c_keep = 1.0 - rho_eff

    eye_d = torch.eye(D_STATE, device=dev, dtype=dt).unsqueeze(0)
    r_mats = []
    a_mats = []
    for k in range(K_STAGES):
        a_k = theta[:, k].view(b, 1, 1) * gens[k].unsqueeze(0)
        a_mats.append(a_k)
        if k >= 4 and use_cayley_schur:
            m_minus = eye_d - 0.5 * a_k
            m_plus = eye_d + 0.5 * a_k
            r_mats.append(torch.linalg.solve(m_minus, m_plus))
        else:
            r_mats.append(torch.matrix_exp(a_k))

    x = torch.cat([v0.unsqueeze(-1), v0.new_zeros(b, D_STATE, K_STAGES)], dim=-1)
    for k in range(K_STAGES):
        rk_x = torch.bmm(r_mats[k], x)
        r_v = rk_x[..., 0]
        rk_j = rk_x[..., 1:]
        g_rv = torch.matmul(r_v, gens[k].transpose(-1, -2))
        if k >= 4 and use_cayley_schur:
            a_sq = torch.bmm(a_mats[k], a_mats[k])
            u_k = torch.linalg.solve(eye_d - 0.25 * a_sq, g_rv.unsqueeze(-1)).squeeze(-1)
        else:
            u_k = g_rv
        ek = F.one_hot(torch.tensor(k, device=dev), num_classes=K_STAGES).to(dtype=dt)
        if use_bilinear_coupling:
            assert phi is not None and psi is not None
            ee_k = erase_eff[:, k : k + 1]
            se_k = sig_e[:, k : k + 1]
            d_rho_k = ee_k * (1.0 - se_k) * psi[:, k, :] * gate_base[:, k : k + 1] + (
                ee_k * dgate_dm[:, k : k + 1]
            ) * ek.unsqueeze(0)
            d_theta_k = beta_v * phi[:, k, :]
        else:
            d_rho_k = (erase_eff[:, k : k + 1] * dgate_dm[:, k : k + 1]) * ek.unsqueeze(0)
            d_theta_k = (beta_v * alpha[:, k : k + 1]) * ek.unsqueeze(0)
        d_theta_k = jac_factors[k].view(b, 1) * d_theta_k

        ck_k = c_keep[:, k : k + 1]
        j_upd = (
            ck_k.unsqueeze(-1) * rk_j
            + (ck_k * u_k).unsqueeze(-1) * d_theta_k.unsqueeze(1)
            + (p_eff[:, k] - r_v).unsqueeze(-1) * d_rho_k.unsqueeze(1)
            + (rho_eff[:, k : k + 1] * dp_dm[:, k]).unsqueeze(-1) * ek.view(1, 1, K_STAGES)
        )
        v_upd = ck_k * r_v + rho_eff[:, k : k + 1] * p_eff[:, k]
        if k == 3 and use_mid_xattn:
            assert mu_slots is not None
            q = F.linear(v_upd, w_xattn_q)
            kp = F.linear(mu_slots, w_xattn_k)
            vp = F.linear(mu_slots, w_xattn_v)
            scores = torch.einsum("nd,njd->nj", q, kp) / 4.0
            attn_w = torch.softmax(scores, dim=-1)
            v_upd = v_upd + gamma_attn * torch.einsum("nj,njd->nd", attn_w, vp)
            k_bar = (attn_w.unsqueeze(-1) * kp).sum(dim=1, keepdim=True)
            dk = kp - k_bar
            dq = F.linear(j_upd.transpose(-1, -2), w_xattn_q)
            d_score = torch.einsum("nkd,njd->nkj", dq, dk) / 4.0
            d_w = d_score * attn_w.unsqueeze(1)
            d_ctx = torch.einsum("nkj,njd->ndk", d_w, vp)
            j_upd = j_upd + gamma_attn * d_ctx
        x = torch.cat([v_upd.unsqueeze(-1), j_upd], dim=-1)
    return x[..., 0].to(dtype=out_dt), x[..., 1:].to(dtype=out_dt)


def _ref_riccati_diffuse(lam: torch.Tensor, theta_q: torch.Tensor, beta_t: torch.Tensor) -> torch.Tensor:
    out_dt = lam.dtype
    lam64 = lam.to(dtype=torch.float64)
    lam_sym = 0.5 * (lam64 + lam64.transpose(-1, -2))
    p_prev = torch.cholesky_inverse(torch.linalg.cholesky(lam_sym))
    q_vec = F.softplus(theta_q.to(dtype=torch.float64))
    p_pred = p_prev + beta_t.to(dtype=torch.float64).view(-1, 1, 1) * torch.diag_embed(q_vec * q_vec).unsqueeze(0)
    p_pred_sym = 0.5 * (p_pred + p_pred.transpose(-1, -2))
    lam_pred = torch.cholesky_inverse(torch.linalg.cholesky(p_pred_sym))
    return (0.5 * (lam_pred + lam_pred.transpose(-1, -2))).to(dtype=out_dt)


def _ref_congruent_decay(lam: torch.Tensor, theta_q: torch.Tensor, lambda_eq: float) -> torch.Tensor:
    out_dt = lam.dtype
    lam64 = lam.to(dtype=torch.float64)
    lam_sym = 0.5 * (lam64 + lam64.transpose(-1, -2))
    tq64 = theta_q.to(dtype=torch.float64)
    d_q = 0.5 * (1.0 + tq64 * torch.rsqrt(1.0 + tq64 * tq64))
    lam_pred = d_q.view(1, 1, K_STAGES) * lam_sym * d_q.view(1, K_STAGES, 1)
    lam_pred = lam_pred + torch.diag((1.0 - d_q * d_q) * float(lambda_eq)).unsqueeze(0)
    return (0.5 * (lam_pred + lam_pred.transpose(-1, -2))).to(dtype=out_dt)


def _reference_cabinet_rollout_head(
    v_seq: torch.Tensor,
    v0_seq: torch.Tensor,
    alpha: torch.Tensor,
    erase_logit: torch.Tensor,
    p_anc: torch.Tensor,
    route_st: torch.Tensor,
    valid_blk: torch.Tensor,
    torus_theta: torch.Tensor,
    g_roots: torch.Tensor,
    w_xattn_q: torch.Tensor,
    w_xattn_k: torch.Tensor,
    w_xattn_v: torch.Tensor,
    gamma_attn: torch.Tensor,
    theta_q: torch.Tensor,
    eta_crys: torch.Tensor | None = None,
    c_cb: torch.Tensor | None = None,
    p_cb: torch.Tensor | None = None,
    phi: torch.Tensor | None = None,
    psi: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    init_state: tuple[torch.Tensor, ...] | None = None,
    use_u1_sinks: bool = True,
    use_mid_xattn: bool = True,
    use_vec_riccati: bool = True,
    use_congruent_decay: bool = True,
    use_cayley_schur: bool = True,
    use_josephson_snap: bool = True,
    use_bilinear_coupling: bool = False,
    control_mode: bool = False,
    n_iters: int = 1,
    gamma_prior: float = 0.3,
    lambda_eq: float = 0.30,
    damping: float = 0.02,
) -> tuple[torch.Tensor, ...]:
    b, t_len, _ = v_seq.shape
    dev, dt = v_seq.device, v_seq.dtype
    eye_k = torch.eye(K_STAGES, device=dev, dtype=dt)
    g_eye = float(gamma_prior) * eye_k.view(1, K_STAGES, K_STAGES)

    if init_state is None:
        mu_slots = torch.zeros(b, K_CAB, K_STAGES, device=dev, dtype=dt)
        lam_slots = g_eye.unsqueeze(1).expand(b, K_CAB, K_STAGES, K_STAGES).clone()
        g_bar = torch.zeros(b, K_CAB, K_STAGES, device=dev, dtype=dt)
        v_prev = torch.zeros(b, D_STATE, device=dev, dtype=dt)
        jac_prev = torch.zeros(b, D_STATE, K_STAGES, device=dev, dtype=dt)
        d_prev_st = torch.zeros(b, K_CAB, device=dev, dtype=dt)
        lam_last = lam_slots[:, 0].clone()
        started = torch.zeros(b, dtype=torch.bool, device=dev)
    else:
        mu_slots, lam_slots, g_bar, v_prev, jac_prev, d_prev_st, lam_last, started = init_state
        lam_slots = 0.5 * (lam_slots + lam_slots.transpose(-1, -2))
        lam_last = 0.5 * (lam_last + lam_last.transpose(-1, -2))
    last_valid_t = torch.full((b,), -1, dtype=torch.long, device=dev)

    v_hats = []
    for t in range(t_len):
        val_t = valid_blk[:, t].to(dtype=torch.bool)
        if not bool(val_t.any()):
            v_hats.append(v_seq[:, t])
            continue
        cont = started & val_t
        beta_t = torch.ones((b,), device=dev, dtype=dt) if beta is None else beta[:, t].reshape(b)

        if bool(cont.any()):
            lam_p_raw = torch.einsum("bd,bdkl->bkl", d_prev_st, lam_slots)
            lam_p_safe = torch.where(cont.view(b, 1, 1), lam_p_raw, g_eye)
            if control_mode:
                raw_g = torch.einsum("bdk,bd->bk", jac_prev, v_seq[:, t] - v_prev)
                g_hat = F.normalize(raw_g, p=2, dim=-1, eps=1e-6)
                g_bar_prev = torch.einsum("bd,bdk->bk", d_prev_st, g_bar)
                cos_g = (g_bar_prev * g_hat).sum(dim=-1)
                lam_coh = torch.exp(-2.5 * F.relu(cos_g - 0.35)).view(b, 1, 1)
                lam_p = g_eye + lam_coh * (lam_p_safe - g_eye)
                g_bar_upd = g_bar + d_prev_st.unsqueeze(-1) * (0.3 * (g_hat - g_bar_prev)).unsqueeze(1)
                g_bar = torch.where(cont.view(b, 1, 1), g_bar_upd, g_bar)
            elif use_congruent_decay:
                lam_p = _ref_congruent_decay(lam_p_safe, theta_q, lambda_eq)
            elif use_vec_riccati:
                lam_p = _ref_riccati_diffuse(lam_p_safe, theta_q, beta_t)
            else:
                lam_p = 0.5 * (lam_p_safe + lam_p_safe.transpose(-1, -2))

            mu_pr = torch.einsum("bd,bdk->bk", d_prev_st, mu_slots)
            can_multistep = cont & (last_valid_t >= 0)
            if n_iters == 1 or not bool(can_multistep.any()):
                err = v_seq[:, t] - v_prev
                j_p = jac_prev
                jtr = beta_t.view(b, 1) * torch.einsum("bdk,bd->bk", j_p, err)
                jtj = beta_t.view(b, 1, 1) * torch.einsum("bdk,bdl->bkl", j_p, j_p)
                lam_upd = 0.5 * ((lam_p + jtj) + (lam_p + jtj).transpose(-1, -2))
                delta = torch.linalg.solve(lam_upd + float(damping) * eye_k.unsqueeze(0), jtr.unsqueeze(-1)).squeeze(-1)
                mu_slots_upd = mu_slots + d_prev_st.unsqueeze(-1) * delta.unsqueeze(1)
                lam_slots_upd = lam_slots + d_prev_st.view(b, K_CAB, 1, 1) * (lam_upd - lam_p_raw).unsqueeze(1)
            else:
                mu_gn = mu_pr
                bi = torch.arange(b, device=dev)
                idx_prev = torch.where(can_multistep, last_valid_t, torch.zeros_like(last_valid_t))
                v0_p = v0_seq[bi, idx_prev]
                al_p = alpha[bi, idx_prev]
                el_p = erase_logit[bi, idx_prev]
                pa_p = p_anc[bi, idx_prev]
                ccb_p = c_cb[bi, idx_prev] if (use_u1_sinks and c_cb is not None) else None
                pcb_p = p_cb[bi, idx_prev] if (use_u1_sinks and p_cb is not None) else None
                phi_p = phi[bi, idx_prev] if (use_bilinear_coupling and phi is not None) else None
                psi_p = psi[bi, idx_prev] if (use_bilinear_coupling and psi is not None) else None
                beta_p = beta[bi, idx_prev].reshape(b) if beta is not None else None
                for it in range(n_iters):
                    if it == 0:
                        vp, jp = v_prev, jac_prev
                    else:
                        vp, jp = _ref_monoid_step(
                            v0_p, al_p, el_p, pa_p, mu_gn, torus_theta, g_roots,
                            w_xattn_q, w_xattn_k, w_xattn_v, gamma_attn,
                            eta_crys=eta_crys, lam_cur=lam_last,
                            c_cb=ccb_p, p_cb=pcb_p, phi=phi_p, psi=psi_p, beta=beta_p,
                            mu_slots=mu_slots if use_mid_xattn else None,
                            use_u1_sinks=use_u1_sinks, use_mid_xattn=use_mid_xattn,
                            use_bilinear_coupling=use_bilinear_coupling,
                            use_cayley_schur=use_cayley_schur,
                            use_josephson_snap=use_josephson_snap,
                        )
                    err_i = v_seq[:, t] - vp
                    jtj_i = beta_t.view(b, 1, 1) * torch.einsum("bdk,bdl->bkl", jp, jp)
                    rhs_i = beta_t.view(b, 1) * torch.einsum("bdk,bd->bk", jp, err_i) - torch.bmm(
                        lam_p, (mu_gn - mu_pr).unsqueeze(-1)
                    ).squeeze(-1)
                    h_i = 0.5 * ((lam_p + jtj_i) + (lam_p + jtj_i).transpose(-1, -2))
                    delta_i = torch.linalg.solve(h_i + float(damping) * eye_k.unsqueeze(0), rhs_i.unsqueeze(-1)).squeeze(-1)
                    mu_gn = mu_gn + delta_i
                _, jp_f = _ref_monoid_step(
                    v0_p, al_p, el_p, pa_p, mu_gn, torus_theta, g_roots,
                    w_xattn_q, w_xattn_k, w_xattn_v, gamma_attn,
                    eta_crys=eta_crys, lam_cur=lam_last,
                    c_cb=ccb_p, p_cb=pcb_p, phi=phi_p, psi=psi_p, beta=beta_p,
                    mu_slots=mu_slots if use_mid_xattn else None,
                    use_u1_sinks=use_u1_sinks, use_mid_xattn=use_mid_xattn,
                    use_bilinear_coupling=use_bilinear_coupling,
                    use_cayley_schur=use_cayley_schur,
                    use_josephson_snap=use_josephson_snap,
                )
                jtj_f = beta_t.view(b, 1, 1) * torch.einsum("bdk,bdl->bkl", jp_f, jp_f)
                lam_upd = 0.5 * ((lam_p + jtj_f) + (lam_p + jtj_f).transpose(-1, -2))
                delta_tot = mu_gn - mu_pr
                mu_slots_upd = mu_slots + d_prev_st.unsqueeze(-1) * delta_tot.unsqueeze(1)
                lam_slots_upd = lam_slots + d_prev_st.view(b, K_CAB, 1, 1) * (lam_upd - lam_p_raw).unsqueeze(1)
                if not bool(can_multistep.all()):
                    err1 = v_seq[:, t] - v_prev
                    jtr1 = beta_t.view(b, 1) * torch.einsum("bdk,bd->bk", jac_prev, err1)
                    jtj1 = beta_t.view(b, 1, 1) * torch.einsum("bdk,bdl->bkl", jac_prev, jac_prev)
                    lam_upd1 = 0.5 * ((lam_p + jtj1) + (lam_p + jtj1).transpose(-1, -2))
                    delta1 = torch.linalg.solve(lam_upd1 + float(damping) * eye_k.unsqueeze(0), jtr1.unsqueeze(-1)).squeeze(-1)
                    mu_slots_1 = mu_slots + d_prev_st.unsqueeze(-1) * delta1.unsqueeze(1)
                    lam_slots_1 = lam_slots + d_prev_st.view(b, K_CAB, 1, 1) * (lam_upd1 - lam_p_raw).unsqueeze(1)
                    mu_slots_upd = torch.where(can_multistep.view(b, 1, 1), mu_slots_upd, mu_slots_1)
                    lam_slots_upd = torch.where(can_multistep.view(b, 1, 1, 1), lam_slots_upd, lam_slots_1)

            mu_slots = torch.where(cont.view(b, 1, 1), mu_slots_upd, mu_slots)
            lam_slots = torch.where(cont.view(b, 1, 1, 1), lam_slots_upd, lam_slots)

        r_t = route_st[:, t]
        mu_cur = torch.einsum("bd,bdk->bk", r_t, mu_slots)
        lam_cur = torch.einsum("bd,bdkl->bkl", r_t, lam_slots)
        v_hat, jac = _ref_monoid_step(
            v0_seq[:, t],
            alpha[:, t],
            erase_logit[:, t],
            p_anc[:, t],
            mu_cur,
            torus_theta,
            g_roots,
            w_xattn_q,
            w_xattn_k,
            w_xattn_v,
            gamma_attn,
            eta_crys=eta_crys,
            lam_cur=lam_cur,
            c_cb=c_cb[:, t] if (use_u1_sinks and c_cb is not None) else None,
            p_cb=p_cb[:, t] if (use_u1_sinks and p_cb is not None) else None,
            phi=phi[:, t] if (use_bilinear_coupling and phi is not None) else None,
            psi=psi[:, t] if (use_bilinear_coupling and psi is not None) else None,
            beta=beta_t if beta is not None else None,
            mu_slots=mu_slots if use_mid_xattn else None,
            use_u1_sinks=use_u1_sinks,
            use_mid_xattn=use_mid_xattn,
            use_bilinear_coupling=use_bilinear_coupling,
            use_cayley_schur=use_cayley_schur,
            use_josephson_snap=use_josephson_snap,
        )

        v_prev = torch.where(val_t.view(b, 1), v_hat, v_prev)
        jac_prev = torch.where(val_t.view(b, 1, 1), jac, jac_prev)
        d_prev_st = torch.where(val_t.view(b, 1), r_t, d_prev_st)
        started = started | val_t
        lam_last = torch.where(val_t.view(b, 1, 1), lam_cur, lam_last)
        last_valid_t = torch.where(val_t, torch.full_like(last_valid_t, t), last_valid_t)
        v_hats.append(torch.where(val_t.view(b, 1), v_hat, v_seq[:, t]))

    v_hat_seq = torch.stack(v_hats, dim=1)
    lam_slots = 0.5 * (lam_slots + lam_slots.transpose(-1, -2))
    lam_last = 0.5 * (lam_last + lam_last.transpose(-1, -2))
    return (
        v_hat_seq,
        v_prev,
        jac_prev,
        lam_last,
        mu_slots,
        lam_slots,
        g_bar,
        v_prev,
        jac_prev,
        d_prev_st,
        started,
    )


def reference_cabinet_snap_rollout(
    v_seq: torch.Tensor,
    v0_seq: torch.Tensor,
    alpha: torch.Tensor,
    erase_logit: torch.Tensor,
    p_anc: torch.Tensor,
    route_st: torch.Tensor,
    valid_blk: torch.Tensor,
    torus_theta: torch.Tensor,
    g_roots: torch.Tensor,
    w_xattn_q: torch.Tensor,
    w_xattn_k: torch.Tensor,
    w_xattn_v: torch.Tensor,
    gamma_attn: torch.Tensor,
    theta_q: torch.Tensor,
    eta_crys: torch.Tensor | None = None,
    c_cb: torch.Tensor | None = None,
    p_cb: torch.Tensor | None = None,
    phi: torch.Tensor | None = None,
    psi: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    init_state: tuple[torch.Tensor, ...] | None = None,
    use_u1_sinks: bool = True,
    use_mid_xattn: bool = True,
    use_vec_riccati: bool = True,
    use_congruent_decay: bool = True,
    use_cayley_schur: bool = True,
    use_josephson_snap: bool = True,
    use_bilinear_coupling: bool = False,
    control_mode: bool = False,
    n_iters: int = 1,
    gamma_prior: float = 0.3,
    lambda_eq: float = 0.30,
    damping: float = 0.02,
) -> tuple[torch.Tensor, ...]:
    """Pure-PyTorch reference matching PersistentCabinetSnapAutograd for H_cab >= 1."""
    unheaded = v_seq.dim() == 3
    if unheaded:
        h_cab = 1
        v_seq_h = v_seq.unsqueeze(1)
        v0_seq_h = v0_seq.unsqueeze(1)
        alpha_h = alpha.unsqueeze(1)
        el_h = erase_logit.unsqueeze(1)
        pa_h = p_anc.unsqueeze(1)
        rt_h = route_st.unsqueeze(1)
        tor_h = torus_theta.unsqueeze(0)
        gr_h = g_roots.unsqueeze(0)
        wq_h = w_xattn_q.unsqueeze(0)
        wk_h = w_xattn_k.unsqueeze(0)
        wv_h = w_xattn_v.unsqueeze(0)
        gam_h = gamma_attn.reshape(1)
        tq_h = theta_q.unsqueeze(0)
        eta_h = eta_crys.unsqueeze(0) if eta_crys is not None else None
        ccb_h = c_cb.unsqueeze(1) if c_cb is not None else None
        pcb_h = p_cb.unsqueeze(1) if p_cb is not None else None
        phi_h = phi.unsqueeze(1) if phi is not None else None
        psi_h = psi.unsqueeze(1) if psi is not None else None
        beta_h = beta.unsqueeze(1) if beta is not None else None
        init_h = tuple(x.unsqueeze(1) for x in init_state) if init_state is not None else None
    else:
        h_cab = v_seq.shape[1]
        v_seq_h, v0_seq_h, alpha_h, el_h, pa_h, rt_h = v_seq, v0_seq, alpha, erase_logit, p_anc, route_st
        tor_h, gr_h, wq_h, wk_h, wv_h, gam_h, tq_h = (
            torus_theta, g_roots, w_xattn_q, w_xattn_k, w_xattn_v, gamma_attn, theta_q,
        )
        eta_h = eta_crys
        ccb_h, pcb_h, phi_h, psi_h, beta_h, init_h = c_cb, p_cb, phi, psi, beta, init_state

    per_head_outs = []
    for h in range(h_cab):
        init_cur = tuple(x[:, h] for x in init_h) if init_h is not None else None
        out_h = _reference_cabinet_rollout_head(
            v_seq_h[:, h], v0_seq_h[:, h], alpha_h[:, h], el_h[:, h], pa_h[:, h], rt_h[:, h], valid_blk,
            tor_h[h], gr_h[h], wq_h[h], wk_h[h], wv_h[h], gam_h[h], tq_h[h],
            eta_crys=eta_h[h] if eta_h is not None else None,
            c_cb=ccb_h[:, h] if ccb_h is not None else None,
            p_cb=pcb_h[:, h] if pcb_h is not None else None,
            phi=phi_h[:, h] if phi_h is not None else None,
            psi=psi_h[:, h] if psi_h is not None else None,
            beta=beta_h[:, h] if beta_h is not None else None,
            init_state=init_cur,
            use_u1_sinks=use_u1_sinks,
            use_mid_xattn=use_mid_xattn,
            use_vec_riccati=use_vec_riccati,
            use_congruent_decay=use_congruent_decay,
            use_cayley_schur=use_cayley_schur,
            use_josephson_snap=use_josephson_snap,
            use_bilinear_coupling=use_bilinear_coupling,
            control_mode=control_mode,
            n_iters=n_iters,
            gamma_prior=gamma_prior,
            lambda_eq=lambda_eq,
            damping=damping,
        )
        per_head_outs.append(out_h)

    stacked = tuple(torch.stack([per_head_outs[h][idx] for h in range(h_cab)], dim=1) for idx in range(11))
    if unheaded:
        return tuple(x.squeeze(1) for x in stacked)
    return stacked


def _reference_kv_ring_head(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    g_all: torch.Tensor,
    valid_blk: torch.Tensor,
    k_tape_0: torch.Tensor,
    v_tape_0: torch.Tensor,
    filled_0: torch.Tensor,
    ptr_0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b, t_len, d_kv = q_all.shape
    inv_sqrt = 1.0 / math.sqrt(float(d_kv))
    g_seq = g_all.reshape(b, t_len, 1)
    k_tape = k_tape_0.clone()
    v_tape = v_tape_0.clone()
    filled = filled_0.clone()
    ptr = ptr_0.clone()
    outs = []
    for t in range(t_len):
        f_safe = torch.where(filled > 1e-8, filled, filled.new_full((), 1e-8))
        scores = torch.bmm(q_all[:, t : t + 1, :], k_tape.transpose(-1, -2)).squeeze(1) * inv_sqrt
        scores = scores + torch.log(f_safe)
        attn = torch.softmax(scores, dim=-1)
        kv_t = torch.bmm(attn.unsqueeze(1), v_tape).squeeze(1)
        outs.append(kv_t)

        gt = g_seq[:, t]
        w_t = gt * ptr
        w_exp = w_t.unsqueeze(-1)
        k_new = k_tape * (1.0 - w_exp) + w_exp * k_all[:, t : t + 1, :]
        v_new = v_tape * (1.0 - w_exp) + w_exp * v_all[:, t : t + 1, :]
        f_new = filled * (1.0 - w_t) + w_t
        p_new = (1.0 - gt) * ptr + gt * torch.roll(ptr, shifts=1, dims=-1)

        vt = valid_blk[:, t].to(dtype=torch.bool)
        k_tape = torch.where(vt.view(b, 1, 1), k_new, k_tape)
        v_tape = torch.where(vt.view(b, 1, 1), v_new, v_tape)
        filled = torch.where(vt.view(b, 1), f_new, filled)
        ptr = torch.where(vt.view(b, 1), p_new, ptr)
    return torch.stack(outs, dim=1), k_tape, v_tape, filled, ptr


def reference_kv_ring_snap(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    g_all: torch.Tensor,
    valid_blk: torch.Tensor,
    k_tape_0: torch.Tensor,
    v_tape_0: torch.Tensor,
    filled_0: torch.Tensor,
    ptr_0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP32 reference for HybridKVRingSnapAutograd (3D or 4D)."""
    unheaded = q_all.dim() == 3
    if unheaded:
        b, t_len, d_kv = q_all.shape
        h_cab = 1
        qh = q_all.unsqueeze(1)
        kh = k_all.unsqueeze(1)
        vh = v_all.unsqueeze(1)
        gh = g_all.reshape(b, 1, t_len)
        kt0 = k_tape_0.unsqueeze(1)
        vt0 = v_tape_0.unsqueeze(1)
        f0 = filled_0.unsqueeze(1)
        p0 = ptr_0.unsqueeze(1)
    else:
        b, h_cab, t_len, d_kv = q_all.shape
        qh, kh, vh = q_all, k_all, v_all
        gh = g_all.reshape(b, h_cab, t_len)
        kt0, vt0, f0, p0 = k_tape_0, v_tape_0, filled_0, ptr_0

    val_exp = valid_blk.unsqueeze(1).expand(b, h_cab, t_len).reshape(b * h_cab, t_len)
    m_kv = kt0.shape[2]
    out, kt, vt, fl, pt = _reference_kv_ring_head(
        qh.reshape(b * h_cab, t_len, d_kv),
        kh.reshape(b * h_cab, t_len, d_kv),
        vh.reshape(b * h_cab, t_len, d_kv),
        gh.reshape(b * h_cab, t_len),
        val_exp,
        kt0.reshape(b * h_cab, m_kv, d_kv),
        vt0.reshape(b * h_cab, m_kv, d_kv),
        f0.reshape(b * h_cab, m_kv),
        p0.reshape(b * h_cab, m_kv),
    )
    out = out.view(b, h_cab, t_len, d_kv)
    kt = kt.view(b, h_cab, m_kv, d_kv)
    vt = vt.view(b, h_cab, m_kv, d_kv)
    fl = fl.view(b, h_cab, m_kv)
    pt = pt.view(b, h_cab, m_kv)
    if unheaded:
        return out.squeeze(1), kt.squeeze(1), vt.squeeze(1), fl.squeeze(1), pt.squeeze(1)
    return out, kt, vt, fl, pt


# ==============================================================================
# CUDA C++ Kernel Source (Strict IEEE FP32, NVRTC, <= 32 KB Bwd Smem for C=16,n=1)
# ==============================================================================

_CUDA_SNAP_SRC = r"""
#define D_STATE 32
#define K_STAGES 8
#define K_CAB 8
#define D_KV 32
#define MAX_M_KV 16
#define XATTN_D 16
#define SYM8 36

__device__ __forceinline__ int sym_idx(int r, int c) {
    if (r > c) { int tmp = r; r = c; c = tmp; }
    return r * 8 - (r * (r - 1)) / 2 + (c - r);
}

__device__ __forceinline__ void sym_rc(int s, int& r, int& c) {
    r = 0;
    int rem_v = s;
    while (rem_v >= (8 - r)) { rem_v -= (8 - r); r++; }
    c = r + rem_v;
}

__device__ __forceinline__ float warp_sum32(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    return val;
}

__device__ __forceinline__ float dev_softplus(float x) {
    float ax = fabsf(x);
    float pos = (x > 0.0f) ? x : 0.0f;
    return pos + log1pf(expf(-ax));
}

__device__ __forceinline__ float dev_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_sinc(float x) {
    float ax = fabsf(x);
    if (ax < 1e-4f) {
        float x2 = x * x;
        return 1.0f - x2 * (1.0f / 6.0f) + x2 * x2 * (1.0f / 120.0f);
    }
    return sinf(x) / x;
}

// ------------------------------------------------------------------------------
// 8x8 Cholesky, Solve, Inverse, Riccati & Congruent Decay
// ------------------------------------------------------------------------------

__device__ __forceinline__ void warp_chol8(const float A[8][8], float L[8][8], int lane) {
    if (lane < 8) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) L[lane][c] = 0.0f;
    }
    __syncwarp(0xffffffffu);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        double ljj_0 = 0.0;
        if (lane == 0) {
            double s = (double)A[j][j];
            #pragma unroll
            for (int p = 0; p < j; ++p) {
                double v = (double)L[j][p];
                s -= v * v;
            }
            double s_safe = (s > 1e-12) ? s : 1e-12;
            ljj_0 = sqrt(s_safe);
            L[j][j] = (float)ljj_0;
        }
        double ljj = __shfl_sync(0xffffffffu, ljj_0, 0);
        if (lane > j && lane < 8) {
            double s = (double)A[lane][j];
            #pragma unroll
            for (int p = 0; p < j; ++p) s -= (double)L[lane][p] * (double)L[j][p];
            L[lane][j] = (float)(s / ljj);
        }
        __syncwarp(0xffffffffu);
    }
}

__device__ __forceinline__ void warp_chol8_solve_vec(
    const float L[8][8],
    const float b[8],
    float x[8],
    int lane
) {
    if (lane == 0) {
        double y[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            double s = (double)b[i];
            #pragma unroll
            for (int p = 0; p < i; ++p) s -= (double)L[i][p] * y[p];
            y[i] = s / (double)L[i][i];
        }
        double xr[8];
        #pragma unroll
        for (int i = 7; i >= 0; --i) {
            double s = y[i];
            #pragma unroll
            for (int p = i + 1; p < 8; ++p) s -= (double)L[p][i] * xr[p];
            xr[i] = s / (double)L[i][i];
            x[i] = (float)xr[i];
        }
    }
    __syncwarp(0xffffffffu);
}

__device__ __forceinline__ void warp_chol8_inv(const float L[8][8], float X[8][8], int lane) {
    if (lane < 8) {
        int c = lane;
        double y[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            double s = (i == c) ? 1.0 : 0.0;
            #pragma unroll
            for (int p = 0; p < i; ++p) s -= (double)L[i][p] * y[p];
            y[i] = s / (double)L[i][i];
        }
        double xc[8];
        #pragma unroll
        for (int i = 7; i >= 0; --i) {
            double s = y[i];
            #pragma unroll
            for (int p = i + 1; p < 8; ++p) s -= (double)L[p][i] * xc[p];
            xc[i] = s / (double)L[i][i];
            X[i][c] = (float)xc[i];
        }
    }
    __syncwarp(0xffffffffu);
}

__device__ __forceinline__ void warp_matmul_abc8(
    const float A[8][8],
    const float B[8][8],
    const float C[8][8],
    float out[8][8],
    int lane
) {
    if (lane < 8) {
        double ab[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            double s = 0.0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) s = fma((double)A[lane][k], (double)B[k][j], s);
            ab[j] = s;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            double s = 0.0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) s = fma(ab[k], (double)C[k][j], s);
            out[lane][j] = (float)s;
        }
    }
    __syncwarp(0xffffffffu);
}

__device__ __forceinline__ void warp_riccati_fwd(
    const float lam_in[8][8],
    const float* __restrict__ theta_q,
    float beta_t,
    float lam_out[8][8],
    float tmp_L[8][8],
    float tmp_P[8][8],
    int lane
) {
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) tmp_P[lane][j] = 0.5f * (lam_in[lane][j] + lam_in[j][lane]);
    }
    __syncwarp(0xffffffffu);
    warp_chol8(tmp_P, tmp_L, lane);
    warp_chol8_inv(tmp_L, tmp_P, lane);
    float q_diag = 0.0f;
    if (lane < 8) {
        float qv = dev_softplus(__ldg(&theta_q[lane]));
        q_diag = beta_t * qv * qv;
    }
    float row[8];
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float sym = 0.5f * (tmp_P[lane][j] + tmp_P[j][lane]);
            if (lane == j) sym += q_diag;
            row[j] = sym;
        }
    }
    __syncwarp(0xffffffffu);
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) tmp_P[lane][j] = row[j];
    }
    __syncwarp(0xffffffffu);
    warp_chol8(tmp_P, tmp_L, lane);
    warp_chol8_inv(tmp_L, lam_out, lane);
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) row[j] = 0.5f * (lam_out[lane][j] + lam_out[j][lane]);
    }
    __syncwarp(0xffffffffu);
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) lam_out[lane][j] = row[j];
    }
    __syncwarp(0xffffffffu);
}

__device__ __forceinline__ void warp_riccati_bwd(
    const float lam_in[8][8],
    const float lam_out[8][8],
    const float d_lam_out[8][8],
    const float* __restrict__ theta_q,
    float beta_t,
    float d_lam_in[8][8],
    float* __restrict__ d_theta_q,
    float& d_beta_t,
    float tmp_L[8][8],
    float tmp_P[8][8],
    float tmp_M[8][8],
    int lane
) {
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) tmp_M[lane][j] = 0.5f * (d_lam_out[lane][j] + d_lam_out[j][lane]);
    }
    __syncwarp(0xffffffffu);
    warp_matmul_abc8(lam_out, tmp_M, lam_out, tmp_P, lane);
    float row0[8];
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) row0[j] = -0.5f * (tmp_P[lane][j] + tmp_P[j][lane]);
    }
    __syncwarp(0xffffffffu);
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) tmp_P[lane][j] = row0[j];
    }
    __syncwarp(0xffffffffu);
    float db_part = 0.0f;
    if (lane < 8) {
        float dp_diag = tmp_P[lane][lane];
        float thq = __ldg(&theta_q[lane]);
        float qv = dev_softplus(thq);
        float sq = dev_sigmoid(thq);
        d_theta_q[lane] += 2.0f * beta_t * qv * sq * dp_diag;
        db_part = dp_diag * qv * qv;
    }
    float db_sum = warp_sum32((lane < 8) ? db_part : 0.0f);
    if (lane == 0) d_beta_t += db_sum;
    __syncwarp(0xffffffffu);

    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) tmp_M[lane][j] = 0.5f * (lam_in[lane][j] + lam_in[j][lane]);
    }
    __syncwarp(0xffffffffu);
    warp_chol8(tmp_M, tmp_L, lane);
    warp_chol8_inv(tmp_L, tmp_M, lane);
    float row[8];
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) row[j] = 0.5f * (tmp_M[lane][j] + tmp_M[j][lane]);
    }
    __syncwarp(0xffffffffu);
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) tmp_M[lane][j] = row[j];
    }
    __syncwarp(0xffffffffu);
    warp_matmul_abc8(tmp_M, tmp_P, tmp_M, d_lam_in, lane);
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) row[j] = -0.5f * (d_lam_in[lane][j] + d_lam_in[j][lane]);
    }
    __syncwarp(0xffffffffu);
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) d_lam_in[lane][j] = row[j];
    }
    __syncwarp(0xffffffffu);
}

__device__ __forceinline__ void warp_congruent_fwd(
    const float lam_in[8][8],
    const float* __restrict__ theta_q,
    float lambda_eq,
    float lam_out[8][8],
    int lane
) {
    float dq_self = 0.0f;
    if (lane < 8) {
        float tq = __ldg(&theta_q[lane]);
        dq_self = 0.5f * (1.0f + tq * rsqrtf(1.0f + tq * tq));
    }
    float dq_arr[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) dq_arr[j] = __shfl_sync(0xffffffffu, dq_self, j);
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float l_sym = 0.5f * (lam_in[lane][j] + lam_in[j][lane]);
            float v = dq_self * l_sym * dq_arr[j];
            if (lane == j) v += (1.0f - dq_self * dq_self) * lambda_eq;
            lam_out[lane][j] = v;
        }
    }
    __syncwarp(0xffffffffu);
}

__device__ __forceinline__ void warp_congruent_bwd(
    const float lam_in[8][8],
    const float d_lam_out[8][8],
    const float* __restrict__ theta_q,
    float lambda_eq,
    float d_lam_in[8][8],
    float* __restrict__ d_theta_q,
    int lane
) {
    float tq = (lane < 8) ? __ldg(&theta_q[lane]) : 0.0f;
    float r_inv = (lane < 8) ? rsqrtf(1.0f + tq * tq) : 0.0f;
    float dq_self = (lane < 8) ? (0.5f * (1.0f + tq * r_inv)) : 0.0f;
    float dq_arr[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) dq_arr[j] = __shfl_sync(0xffffffffu, dq_self, j);
    if (lane < 8) {
        float g_dq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float g_sym = 0.5f * (d_lam_out[lane][j] + d_lam_out[j][lane]);
            float l_sym = 0.5f * (lam_in[lane][j] + lam_in[j][lane]);
            d_lam_in[lane][j] = dq_self * dq_arr[j] * g_sym;
            g_dq += 2.0f * g_sym * l_sym * dq_arr[j];
        }
        g_dq -= 2.0f * dq_self * lambda_eq * d_lam_out[lane][lane];
        d_theta_q[lane] += g_dq * (0.5f * r_inv * r_inv * r_inv);
    }
    __syncwarp(0xffffffffu);
}

// ------------------------------------------------------------------------------
// Mid-Trunk Cross-Attention Forward + Backward (Scratch-Buffer Based)
// ------------------------------------------------------------------------------
// xattn_scratch layout (856 floats = 3424 B):
//   [0..128)    k_proj[8][16]
//   [128..384)  v_proj[8][32]
//   [384..512)  d_k[8][16]
//   [512..768)  d_v[8][32]
//   [768..784)  q_vec[16]
//   [784..800)  kbar[16]
//   [800..816)  d_q[16]
//   [816..832)  d_kbar[16]
//   [832..840)  attn_w[8]
//   [840..848)  d_w[8]
//   [848..856)  d_s[8]

__device__ __forceinline__ void warp_xattn_fwd(
    float x_sh[9][32],
    const float mu_slots[8][8],
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    float gamma_attn,
    float* x_scr,
    int lane
) {
    float (*k_proj)[16] = reinterpret_cast<float (*)[16]>(x_scr);
    float (*v_proj)[32] = reinterpret_cast<float (*)[32]>(x_scr + 128);
    float* q_vec = x_scr + 768;
    float* kbar = x_scr + 784;
    float* attn_w = x_scr + 832;

    if (lane < 16) {
        float acc = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < 32; ++d) acc = fmaf(__ldg(&w_q[lane * 32 + d]), x_sh[0][d], acc);
        q_vec[lane] = acc;
    }
    if (lane < 8) {
        int j = lane;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            float acc = 0.0f;
            #pragma unroll
            for (int l = 0; l < 8; ++l) acc = fmaf(__ldg(&w_k[d * 8 + l]), mu_slots[j][l], acc);
            k_proj[j][d] = acc;
        }
    }
    for (int idx = lane; idx < 8 * 32; idx += 32) {
        int j = idx >> 5;
        int d = idx & 31;
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc = fmaf(__ldg(&w_v[d * 8 + l]), mu_slots[j][l], acc);
        v_proj[j][d] = acc;
    }
    __syncwarp(0xffffffffu);

    if (lane == 0) {
        float sc[8];
        float mx = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) dot = fmaf(q_vec[d], k_proj[j][d], dot);
            sc[j] = dot * 0.25f;
            if (sc[j] > mx) mx = sc[j];
        }
        float esum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { sc[j] = expf(sc[j] - mx); esum += sc[j]; }
        #pragma unroll
        for (int j = 0; j < 8; ++j) attn_w[j] = sc[j] / esum;
    }
    __syncwarp(0xffffffffu);

    float ctx = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ctx = fmaf(attn_w[j], v_proj[j][lane], ctx);
    x_sh[0][lane] += gamma_attn * ctx;

    if (lane < 16) {
        float kb = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) kb = fmaf(attn_w[j], k_proj[j][lane], kb);
        kbar[lane] = kb;
    }
    __syncwarp(0xffffffffu);

    for (int c = 1; c <= K_STAGES; ++c) {
        float dq_d = 0.0f;
        if (lane < 16) {
            #pragma unroll 4
            for (int d = 0; d < 32; ++d) dq_d = fmaf(__ldg(&w_q[lane * 32 + d]), x_sh[c][d], dq_d);
        }
        float d_ctx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float dk_l = (lane < 16) ? (k_proj[j][lane] - kbar[lane]) : 0.0f;
            float ds = warp_sum32(dq_d * dk_l) * 0.25f;
            float dw = attn_w[j] * ds;
            d_ctx = fmaf(dw, v_proj[j][lane], d_ctx);
        }
        x_sh[c][lane] += gamma_attn * d_ctx;
    }
    __syncwarp(0xffffffffu);
}

__device__ __forceinline__ void warp_xattn_bwd(
    const float x_in[9][32],
    float d_x[9][32],
    const float mu_slots[8][8],
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    float gamma_attn,
    float d_mu_slots[8][8],
    float* __restrict__ d_w_q,
    float* __restrict__ d_w_k,
    float* __restrict__ d_w_v,
    float& d_gamma_attn,
    float* x_scr,
    int lane
) {
    float (*k_proj)[16] = reinterpret_cast<float (*)[16]>(x_scr);
    float (*v_proj)[32] = reinterpret_cast<float (*)[32]>(x_scr + 128);
    float (*d_k)[16] = reinterpret_cast<float (*)[16]>(x_scr + 384);
    float (*d_v)[32] = reinterpret_cast<float (*)[32]>(x_scr + 512);
    float* q_vec = x_scr + 768;
    float* kbar = x_scr + 784;
    float* d_q = x_scr + 800;
    float* d_kbar = x_scr + 816;
    float* attn_w = x_scr + 832;
    float* d_w = x_scr + 840;
    float* d_s = x_scr + 848;

    if (lane < 16) {
        float acc = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < 32; ++d) acc = fmaf(__ldg(&w_q[lane * 32 + d]), x_in[0][d], acc);
        q_vec[lane] = acc;
        d_q[lane] = 0.0f;
        d_kbar[lane] = 0.0f;
    }
    if (lane < 8) {
        int j = lane;
        d_w[j] = 0.0f;
        d_s[j] = 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            float acc = 0.0f;
            #pragma unroll
            for (int l = 0; l < 8; ++l) acc = fmaf(__ldg(&w_k[d * 8 + l]), mu_slots[j][l], acc);
            k_proj[j][d] = acc;
            d_k[j][d] = 0.0f;
        }
    }
    for (int idx = lane; idx < 8 * 32; idx += 32) {
        int j = idx >> 5;
        int d = idx & 31;
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc = fmaf(__ldg(&w_v[d * 8 + l]), mu_slots[j][l], acc);
        v_proj[j][d] = acc;
        d_v[j][d] = 0.0f;
    }
    __syncwarp(0xffffffffu);

    if (lane == 0) {
        float sc[8];
        float mx = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) dot = fmaf(q_vec[d], k_proj[j][d], dot);
            sc[j] = dot * 0.25f;
            if (sc[j] > mx) mx = sc[j];
        }
        float esum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { sc[j] = expf(sc[j] - mx); esum += sc[j]; }
        #pragma unroll
        for (int j = 0; j < 8; ++j) attn_w[j] = sc[j] / esum;
    }
    __syncwarp(0xffffffffu);

    if (lane < 16) {
        float kb = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) kb = fmaf(attn_w[j], k_proj[j][lane], kb);
        kbar[lane] = kb;
    }
    __syncwarp(0xffffffffu);

    float ctx_v = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ctx_v = fmaf(attn_w[j], v_proj[j][lane], ctx_v);
    float dv_out = d_x[0][lane];
    float dg_acc = warp_sum32(dv_out * ctx_v);
    float d_c = gamma_attn * dv_out;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float vj = v_proj[j][lane];
        d_v[j][lane] += attn_w[j] * d_c;
        float dw_j = warp_sum32(d_c * vj);
        if (lane == 0) d_w[j] += dw_j;
    }
    __syncwarp(0xffffffffu);

    for (int col = 1; col <= K_STAGES; ++col) {
        float dq_l = 0.0f;
        if (lane < 16) {
            #pragma unroll 4
            for (int d = 0; d < 32; ++d) dq_l = fmaf(__ldg(&w_q[lane * 32 + d]), x_in[col][d], dq_l);
        }
        float ds_j[8], dw_l[8];
        float dc_l = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float dk_l = (lane < 16) ? (k_proj[j][lane] - kbar[lane]) : 0.0f;
            ds_j[j] = warp_sum32(dq_l * dk_l) * 0.25f;
            dw_l[j] = attn_w[j] * ds_j[j];
            dc_l = fmaf(dw_l[j], v_proj[j][lane], dc_l);
        }
        float dj_out = d_x[col][lane];
        dg_acc += warp_sum32(dj_out * dc_l);
        float d_dc_l = gamma_attn * dj_out;

        float d_dq_l = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            d_v[j][lane] += dw_l[j] * d_dc_l;
            float d_dw_lj = warp_sum32(d_dc_l * v_proj[j][lane]);
            float d_ds_lj = attn_w[j] * d_dw_lj;
            if (lane == 0) d_w[j] += d_dw_lj * ds_j[j];
            if (lane < 16) {
                float dk_l = k_proj[j][lane] - kbar[lane];
                d_dq_l = fmaf(0.25f * d_ds_lj, dk_l, d_dq_l);
                float d_dk_l = 0.25f * d_ds_lj * dq_l;
                d_k[j][lane] += d_dk_l;
                d_kbar[lane] -= d_dk_l;
            }
        }
        float dj_add = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            float dqp = __shfl_sync(0xffffffffu, d_dq_l, p);
            dj_add = fmaf(__ldg(&w_q[p * 32 + lane]), dqp, dj_add);
            d_w_q[p * 32 + lane] += dqp * x_in[col][lane];
        }
        d_x[col][lane] += dj_add;
        __syncwarp(0xffffffffu);
    }
    if (lane == 0) d_gamma_attn += dg_acc;
    __syncwarp(0xffffffffu);

    if (lane < 16) {
        float dkb = d_kbar[lane];
        #pragma unroll
        for (int j = 0; j < 8; ++j) d_k[j][lane] += attn_w[j] * dkb;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float add_dw = warp_sum32((lane < 16) ? (d_kbar[lane] * k_proj[j][lane]) : 0.0f);
        if (lane == 0) d_w[j] += add_dw;
    }
    __syncwarp(0xffffffffu);

    if (lane == 0) {
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot += attn_w[j] * d_w[j];
        #pragma unroll
        for (int j = 0; j < 8; ++j) d_s[j] = attn_w[j] * (d_w[j] - dot);
    }
    __syncwarp(0xffffffffu);

    if (lane < 16) {
        float dq_v = 0.0f;
        float qv = q_vec[lane];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float dsj = 0.25f * d_s[j];
            dq_v = fmaf(dsj, k_proj[j][lane], dq_v);
            d_k[j][lane] += dsj * qv;
        }
        d_q[lane] = dq_v;
    }
    __syncwarp(0xffffffffu);

    float dv_add = 0.0f;
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        float dqp = __shfl_sync(0xffffffffu, d_q[p], p);
        dv_add = fmaf(__ldg(&w_q[p * 32 + lane]), dqp, dv_add);
        d_w_q[p * 32 + lane] += dqp * x_in[0][lane];
    }
    d_x[0][lane] += dv_add;
    __syncwarp(0xffffffffu);

    if (lane < 8) {
        int j = lane;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            float g = 0.0f;
            #pragma unroll
            for (int p = 0; p < 16; ++p) g = fmaf(__ldg(&w_k[p * 8 + l]), d_k[j][p], g);
            #pragma unroll
            for (int d = 0; d < 32; ++d) g = fmaf(__ldg(&w_v[d * 8 + l]), d_v[j][d], g);
            d_mu_slots[j][l] += g;
        }
    }
    for (int idx = lane; idx < 16 * 8; idx += 32) {
        int p = idx >> 3, l = idx & 7;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(d_k[j][p], mu_slots[j][l], acc);
        d_w_k[idx] += acc;
    }
    for (int idx = lane; idx < 32 * 8; idx += 32) {
        int d = idx >> 3, l = idx & 7;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(d_v[j][d], mu_slots[j][l], acc);
        d_w_v[idx] += acc;
    }
    __syncwarp(0xffffffffu);
}

// ------------------------------------------------------------------------------
// 8-Stage Affine Monoid + Josephson Snap + Cayley Schur Forward & Backward
// ------------------------------------------------------------------------------

__device__ __forceinline__ void monoid_stage_eval_params(
    int k,
    const float m_vec[8],
    const float* __restrict__ alpha,
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    float beta_t,
    int use_u1_sinks,
    int use_bilinear,
    int lane,
    float& thk_raw,
    float dtheta_raw[8],
    float& sig_e,
    float& ek,
    float& p_eff,
    float& dp,
    float& sig_c,
    float& d_dot,
    float& gate_base,
    float& dgate,
    float& rho_k,
    float& c_k,
    float drho[8]
) {
    float mk = m_vec[k];
    if (use_bilinear) {
        float ph_dot = 0.0f;
        float ps_dot = 0.0f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            float ml = m_vec[l];
            float phkl = __ldg(&phi[k * 8 + l]);
            float pskl = __ldg(&psi[k * 8 + l]);
            ph_dot = fmaf(phkl, ml, ph_dot);
            ps_dot = fmaf(pskl, ml, ps_dot);
            dtheta_raw[l] = beta_t * phkl;
        }
        thk_raw = beta_t * ph_dot;
        sig_e = dev_sigmoid(__ldg(&erase_logit[k]) + ps_dot);
        ek = beta_t * sig_e;
    } else {
        float alk = __ldg(&alpha[k]);
        thk_raw = beta_t * alk * mk;
        #pragma unroll
        for (int l = 0; l < 8; ++l) dtheta_raw[l] = (l == k) ? (beta_t * alk) : 0.0f;
        sig_e = dev_sigmoid(__ldg(&erase_logit[k]));
        ek = beta_t * sig_e;
    }

    float pak = __ldg(&p_anc[k * D_STATE + lane]);
    float th = tanhf(mk);
    float dth = 1.0f - th * th;

    if (use_u1_sinks) {
        float ccb = __ldg(&c_cb[k]);
        float pcb = __ldg(&p_cb[k * D_STATE + lane]);
        p_eff = pak + 0.5f * th * pcb;
        dp = 0.5f * dth * pcb;
        float dot_p_pcb = warp_sum32(p_eff * pcb);
        d_dot = warp_sum32(pcb * dp) * 0.125f;
        sig_c = dev_sigmoid(ccb + dot_p_pcb * 0.125f);
        float dsig = sig_c * (1.0f - sig_c) * d_dot;
        gate_base = 0.25f * sig_c + 0.75f * (th * th);
        dgate = 0.25f * dsig + 1.5f * th * dth;
    } else {
        p_eff = pak;
        dp = 0.0f;
        sig_c = 0.0f;
        d_dot = 0.0f;
        gate_base = th * th;
        dgate = 2.0f * th * dth;
    }

    rho_k = ek * gate_base;
    c_k = 1.0f - rho_k;
    if (use_bilinear) {
        float deg = ek * (1.0f - sig_e);
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            float pskl = __ldg(&psi[k * 8 + l]);
            drho[l] = deg * pskl * gate_base + ((l == k) ? (ek * dgate) : 0.0f);
        }
    } else {
        #pragma unroll
        for (int l = 0; l < 8; ++l) drho[l] = (l == k) ? (ek * dgate) : 0.0f;
    }
}

__device__ __forceinline__ void monoid_stage_fwd_one(
    int k,
    float x_sh[9][32],
    const float m_vec[8],
    const float lam_cur_diag[4],
    const float* __restrict__ alpha,
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    float beta_t,
    const float* __restrict__ torus_theta,
    const float* __restrict__ root_z,
    const float* __restrict__ root_w,
    const float* __restrict__ eta_crys,
    int use_u1_sinks,
    int use_bilinear,
    int use_cayley_schur,
    int use_josephson_snap,
    int lane
) {
    float thk_raw, dtheta_raw[8], sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho[8];
    monoid_stage_eval_params(
        k, m_vec, alpha, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta_t,
        use_u1_sinks, use_bilinear, lane,
        thk_raw, dtheta_raw, sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho
    );

    float thk = thk_raw;
    float dtheta[8];
    if (k < 4 && use_josephson_snap) {
        float lam_kk = lam_cur_diag[k];
        float eta_k = __ldg(&eta_crys[k]);
        float r_eta = rsqrtf(1.0f + eta_k * eta_k);
        float s_eta = 0.5f * (1.0f + eta_k * r_eta);
        float kappa_ek = 0.95f * s_eta * (lam_kk / (1.0f + lam_kk));
        float arg8 = 8.0f * thk_raw;
        thk = thk_raw - (kappa_ek * 0.125f) * sinf(arg8);
        float jac_factor = 1.0f - kappa_ek * cosf(arg8);
        #pragma unroll
        for (int l = 0; l < 8; ++l) dtheta[l] = jac_factor * dtheta_raw[l];
    } else {
        #pragma unroll
        for (int l = 0; l < 8; ++l) dtheta[l] = dtheta_raw[l];
    }

    const int hd = lane >> 1;
    const int is_odd = lane & 1;
    float rv, rj[8], uk;

    if (k < 4) {
        int in_band = (hd >= 4 * k && hd < 4 * k + 4);
        float tw = in_band ? __ldg(&torus_theta[k * 16 + hd]) : 0.0f;
        float ang = thk * tw;
        float ca = cosf(ang);
        float sa = sinf(ang);
        float v = x_sh[0][lane];
        float vp = __shfl_xor_sync(0xffffffffu, v, 1);
        rv = is_odd ? (sa * vp + ca * v) : (ca * v - sa * vp);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float jc = x_sh[1 + c][lane];
            float jp = __shfl_xor_sync(0xffffffffu, jc, 1);
            rj[c] = is_odd ? (sa * jp + ca * jc) : (ca * jc - sa * jp);
        }
        float rvp = __shfl_xor_sync(0xffffffffu, rv, 1);
        uk = is_odd ? (tw * rvp) : (-tw * rvp);
    } else {
        int jr = k - 4;
        const float* Z = root_z + jr * 1024;
        float y[9];
        #pragma unroll
        for (int c = 0; c < 9; ++c) y[c] = 0.0f;
        #pragma unroll
        for (int row = 0; row < 32; row += 4) {
            float z0 = __ldg(&Z[(row + 0) * 32 + lane]);
            float z1 = __ldg(&Z[(row + 1) * 32 + lane]);
            float z2 = __ldg(&Z[(row + 2) * 32 + lane]);
            float z3 = __ldg(&Z[(row + 3) * 32 + lane]);
            #pragma unroll
            for (int c = 0; c < 9; ++c) {
                float4 xv = *reinterpret_cast<const float4*>(&x_sh[c][row]);
                y[c] = fmaf(z0, xv.x, y[c]);
                y[c] = fmaf(z1, xv.y, y[c]);
                y[c] = fmaf(z2, xv.z, y[c]);
                y[c] = fmaf(z3, xv.w, y[c]);
            }
        }
        float rw = __ldg(&root_w[jr * 16 + hd]);
        float ang = thk * rw;
        float ca, sa, rw_eff;
        if (use_cayley_schur) {
            float u = 0.5f * ang;
            float inv = 1.0f / (1.0f + u * u);
            ca = (1.0f - u * u) * inv;
            sa = 2.0f * u * inv;
            rw_eff = rw * inv;
        } else {
            ca = cosf(ang);
            sa = sinf(ang);
            rw_eff = rw;
        }
        float yv = y[0];
        float yvp = __shfl_xor_sync(0xffffffffu, yv, 1);
        float ryv = is_odd ? (-sa * yvp + ca * yv) : (ca * yv + sa * yvp);
        float ryvp = __shfl_xor_sync(0xffffffffu, ryv, 1);
        float tyv = is_odd ? (-rw_eff * ryvp) : (rw_eff * ryvp);
        float ryj[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float yjc = y[1 + c];
            float yjcp = __shfl_xor_sync(0xffffffffu, yjc, 1);
            ryj[c] = is_odd ? (-sa * yjcp + ca * yjc) : (ca * yjc + sa * yjcp);
        }
        x_sh[0][lane] = ryv;
        #pragma unroll
        for (int c = 0; c < 8; ++c) x_sh[1 + c][lane] = ryj[c];
        __syncwarp(0xffffffffu);
        float out_v = 0.0f;
        float out_j[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) out_j[c] = 0.0f;
        #pragma unroll
        for (int col = 0; col < 32; col += 4) {
            float z0 = __ldg(&Z[lane * 32 + col + 0]);
            float z1 = __ldg(&Z[lane * 32 + col + 1]);
            float z2 = __ldg(&Z[lane * 32 + col + 2]);
            float z3 = __ldg(&Z[lane * 32 + col + 3]);
            #pragma unroll
            for (int c = 0; c < 9; ++c) {
                float4 yv4 = *reinterpret_cast<const float4*>(&x_sh[c][col]);
                if (c == 0) {
                    out_v = fmaf(z0, yv4.x, out_v);
                    out_v = fmaf(z1, yv4.y, out_v);
                    out_v = fmaf(z2, yv4.z, out_v);
                    out_v = fmaf(z3, yv4.w, out_v);
                } else {
                    out_j[c - 1] = fmaf(z0, yv4.x, out_j[c - 1]);
                    out_j[c - 1] = fmaf(z1, yv4.y, out_j[c - 1]);
                    out_j[c - 1] = fmaf(z2, yv4.z, out_j[c - 1]);
                    out_j[c - 1] = fmaf(z3, yv4.w, out_j[c - 1]);
                }
            }
        }
        rv = out_v;
        #pragma unroll
        for (int c = 0; c < 8; ++c) rj[c] = out_j[c];
        x_sh[0][lane] = tyv;
        __syncwarp(0xffffffffu);
        float u_acc = 0.0f;
        #pragma unroll
        for (int col = 0; col < 32; col += 4) {
            float4 tv4 = *reinterpret_cast<const float4*>(&x_sh[0][col]);
            u_acc = fmaf(__ldg(&Z[lane * 32 + col + 0]), tv4.x, u_acc);
            u_acc = fmaf(__ldg(&Z[lane * 32 + col + 1]), tv4.y, u_acc);
            u_acc = fmaf(__ldg(&Z[lane * 32 + col + 2]), tv4.z, u_acc);
            u_acc = fmaf(__ldg(&Z[lane * 32 + col + 3]), tv4.w, u_acc);
        }
        uk = u_acc;
    }

    x_sh[0][lane] = c_k * rv + rho_k * p_eff;
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        x_sh[1 + l][lane] = c_k * rj[l] + c_k * dtheta[l] * uk + (p_eff - rv) * drho[l] + ((l == k) ? (rho_k * dp) : 0.0f);
    }
    __syncwarp(0xffffffffu);
}

__device__ __forceinline__ void monoid_stage_bwd_one(
    int k,
    const float x_in[9][32],
    float d_x[9][32],
    float scr_x[9][32],
    const float m_vec[8],
    const float lam_cur_diag[4],
    const float* __restrict__ alpha,
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    float beta_t,
    const float* __restrict__ torus_theta,
    const float* __restrict__ root_z,
    const float* __restrict__ root_w,
    const float* __restrict__ eta_crys,
    int use_u1_sinks,
    int use_bilinear,
    int use_cayley_schur,
    int use_josephson_snap,
    float d_m[8],
    float* __restrict__ d_alpha,
    float* __restrict__ d_erase_logit,
    float* __restrict__ d_p_anc,
    float* __restrict__ d_c_cb,
    float* __restrict__ d_p_cb,
    float* __restrict__ d_phi,
    float* __restrict__ d_psi,
    float& d_beta_t,
    float* __restrict__ d_torus_theta,
    float* __restrict__ d_B_schur,
    float* __restrict__ d_eta_crys,
    float* __restrict__ d_lam_cur_diag,
    int lane
) {
    float thk_raw, dtheta_raw[8], sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho[8];
    monoid_stage_eval_params(
        k, m_vec, alpha, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta_t,
        use_u1_sinks, use_bilinear, lane,
        thk_raw, dtheta_raw, sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho
    );

    float thk = thk_raw;
    float dtheta[8];
    float lam_kk = 0.0f, r_eta = 0.0f, s_eta = 0.0f, kappa_ek = 0.0f, sin8 = 0.0f, cos8 = 0.0f, jac_factor = 1.0f;
    if (k < 4 && use_josephson_snap) {
        lam_kk = lam_cur_diag[k];
        float eta_k = __ldg(&eta_crys[k]);
        r_eta = rsqrtf(1.0f + eta_k * eta_k);
        s_eta = 0.5f * (1.0f + eta_k * r_eta);
        kappa_ek = 0.95f * s_eta * (lam_kk / (1.0f + lam_kk));
        float arg8 = 8.0f * thk_raw;
        sin8 = sinf(arg8);
        cos8 = cosf(arg8);
        thk = thk_raw - (kappa_ek * 0.125f) * sin8;
        jac_factor = 1.0f - kappa_ek * cos8;
        #pragma unroll
        for (int l = 0; l < 8; ++l) dtheta[l] = jac_factor * dtheta_raw[l];
    } else {
        #pragma unroll
        for (int l = 0; l < 8; ++l) dtheta[l] = dtheta_raw[l];
    }

    const int hd = lane >> 1;
    const int is_odd = lane & 1;

    float rv, rj[8], uk;
    float y_in[9], ry[9];
    float tyv_lane = 0.0f;
    if (k < 4) {
        int in_band = (hd >= 4 * k && hd < 4 * k + 4);
        float tw = in_band ? __ldg(&torus_theta[k * 16 + hd]) : 0.0f;
        float ang = thk * tw;
        float ca = cosf(ang);
        float sa = sinf(ang);
        float v = x_in[0][lane];
        float vp = __shfl_xor_sync(0xffffffffu, v, 1);
        rv = is_odd ? (sa * vp + ca * v) : (ca * v - sa * vp);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float jc = x_in[1 + c][lane];
            float jp = __shfl_xor_sync(0xffffffffu, jc, 1);
            rj[c] = is_odd ? (sa * jp + ca * jc) : (ca * jc - sa * jp);
        }
        float rvp = __shfl_xor_sync(0xffffffffu, rv, 1);
        uk = is_odd ? (tw * rvp) : (-tw * rvp);
    } else {
        int jr = k - 4;
        const float* Z = root_z + jr * 1024;
        #pragma unroll
        for (int c = 0; c < 9; ++c) y_in[c] = 0.0f;
        #pragma unroll
        for (int row = 0; row < 32; row += 4) {
            float z0 = __ldg(&Z[(row + 0) * 32 + lane]);
            float z1 = __ldg(&Z[(row + 1) * 32 + lane]);
            float z2 = __ldg(&Z[(row + 2) * 32 + lane]);
            float z3 = __ldg(&Z[(row + 3) * 32 + lane]);
            #pragma unroll
            for (int c = 0; c < 9; ++c) {
                float4 xv = *reinterpret_cast<const float4*>(&x_in[c][row]);
                y_in[c] = fmaf(z0, xv.x, y_in[c]);
                y_in[c] = fmaf(z1, xv.y, y_in[c]);
                y_in[c] = fmaf(z2, xv.z, y_in[c]);
                y_in[c] = fmaf(z3, xv.w, y_in[c]);
            }
        }
        float rw = __ldg(&root_w[jr * 16 + hd]);
        float ang = thk * rw;
        float ca, sa, rw_eff;
        if (use_cayley_schur) {
            float u = 0.5f * ang;
            float inv = 1.0f / (1.0f + u * u);
            ca = (1.0f - u * u) * inv;
            sa = 2.0f * u * inv;
            rw_eff = rw * inv;
        } else {
            ca = cosf(ang);
            sa = sinf(ang);
            rw_eff = rw;
        }
        #pragma unroll
        for (int c = 0; c < 9; ++c) {
            float yc = y_in[c];
            float ycp = __shfl_xor_sync(0xffffffffu, yc, 1);
            ry[c] = is_odd ? (-sa * ycp + ca * yc) : (ca * yc + sa * ycp);
            scr_x[c][lane] = ry[c];
        }
        __syncwarp(0xffffffffu);
        float ryvp = __shfl_xor_sync(0xffffffffu, ry[0], 1);
        tyv_lane = is_odd ? (-rw_eff * ryvp) : (rw_eff * ryvp);
        float out_v = 0.0f;
        float out_j[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) out_j[c] = 0.0f;
        #pragma unroll
        for (int col = 0; col < 32; col += 4) {
            float z0 = __ldg(&Z[lane * 32 + col + 0]);
            float z1 = __ldg(&Z[lane * 32 + col + 1]);
            float z2 = __ldg(&Z[lane * 32 + col + 2]);
            float z3 = __ldg(&Z[lane * 32 + col + 3]);
            #pragma unroll
            for (int c = 0; c < 9; ++c) {
                float4 yv4 = *reinterpret_cast<const float4*>(&scr_x[c][col]);
                if (c == 0) {
                    out_v = fmaf(z0, yv4.x, out_v);
                    out_v = fmaf(z1, yv4.y, out_v);
                    out_v = fmaf(z2, yv4.z, out_v);
                    out_v = fmaf(z3, yv4.w, out_v);
                } else {
                    out_j[c - 1] = fmaf(z0, yv4.x, out_j[c - 1]);
                    out_j[c - 1] = fmaf(z1, yv4.y, out_j[c - 1]);
                    out_j[c - 1] = fmaf(z2, yv4.z, out_j[c - 1]);
                    out_j[c - 1] = fmaf(z3, yv4.w, out_j[c - 1]);
                }
            }
        }
        rv = out_v;
        #pragma unroll
        for (int c = 0; c < 8; ++c) rj[c] = out_j[c];
        scr_x[0][lane] = tyv_lane;
        __syncwarp(0xffffffffu);
        float u_acc = 0.0f;
        #pragma unroll
        for (int col = 0; col < 32; col += 4) {
            float4 tv4 = *reinterpret_cast<const float4*>(&scr_x[0][col]);
            u_acc = fmaf(__ldg(&Z[lane * 32 + col + 0]), tv4.x, u_acc);
            u_acc = fmaf(__ldg(&Z[lane * 32 + col + 1]), tv4.y, u_acc);
            u_acc = fmaf(__ldg(&Z[lane * 32 + col + 2]), tv4.z, u_acc);
            u_acc = fmaf(__ldg(&Z[lane * 32 + col + 3]), tv4.w, u_acc);
        }
        uk = u_acc;
    }

    float dv_out = d_x[0][lane];
    float d_rv = c_k * dv_out;
    float d_uk = 0.0f;
    float d_peff = rho_k * dv_out;
    float d_dp = rho_k * d_x[1 + k][lane];
    float d_ck = warp_sum32(dv_out * rv);
    float d_rho_k = warp_sum32(dv_out * p_eff) + warp_sum32(d_x[1 + k][lane] * dp);
    float d_dtheta[8], d_drho[8], d_rj[8];

    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        float dj_l = d_x[1 + l][lane];
        d_rj[l] = c_k * dj_l;
        d_rv -= drho[l] * dj_l;
        d_uk += c_k * dtheta[l] * dj_l;
        d_peff += drho[l] * dj_l;
        d_ck += warp_sum32(dj_l * (rj[l] + dtheta[l] * uk));
        d_dtheta[l] = c_k * warp_sum32(dj_l * uk);
        d_drho[l] = warp_sum32(dj_l * (p_eff - rv));
    }
    d_rho_k -= d_ck;

    float d_thk = 0.0f;
    if (k < 4) {
        int in_band = (hd >= 4 * k && hd < 4 * k + 4);
        float tw = in_band ? __ldg(&torus_theta[k * 16 + hd]) : 0.0f;
        float ang = thk * tw;
        float ca = cosf(ang);
        float sa = sinf(ang);

        float dup = __shfl_xor_sync(0xffffffffu, d_uk, 1);
        float d_rv_from_u = is_odd ? (-tw * dup) : (tw * dup);
        float d_rv_tot = d_rv + d_rv_from_u;

        float du_even = __shfl_sync(0xffffffffu, d_uk, lane & ~1);
        float du_odd  = __shfl_sync(0xffffffffu, d_uk, (lane & ~1) + 1);
        float rv_even = __shfl_sync(0xffffffffu, rv, lane & ~1);
        float rv_odd  = __shfl_sync(0xffffffffu, rv, (lane & ~1) + 1);
        float dw_direct = -du_even * rv_odd + du_odd * rv_even;

        float drv_even = __shfl_sync(0xffffffffu, d_rv_tot, lane & ~1);
        float drv_odd  = __shfl_sync(0xffffffffu, d_rv_tot, (lane & ~1) + 1);
        float pair_rot = (-drv_even * rv_odd + drv_odd * rv_even);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float drj_e = __shfl_sync(0xffffffffu, d_rj[c], lane & ~1);
            float drj_o = __shfl_sync(0xffffffffu, d_rj[c], (lane & ~1) + 1);
            float rj_e = __shfl_sync(0xffffffffu, rj[c], lane & ~1);
            float rj_o = __shfl_sync(0xffffffffu, rj[c], (lane & ~1) + 1);
            pair_rot += (-drj_e * rj_o + drj_o * rj_e);
        }
        if (is_odd == 0 && in_band) d_torus_theta[k * 16 + hd] += dw_direct + thk * pair_rot;
        d_thk = warp_sum32((is_odd == 0 && in_band) ? (tw * pair_rot) : 0.0f);

        float drvp = __shfl_xor_sync(0xffffffffu, d_rv_tot, 1);
        d_x[0][lane] = is_odd ? (-sa * drvp + ca * d_rv_tot) : (ca * d_rv_tot + sa * drvp);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float drjc = d_rj[c];
            float drjp = __shfl_xor_sync(0xffffffffu, drjc, 1);
            d_x[1 + c][lane] = is_odd ? (-sa * drjp + ca * drjc) : (ca * drjc + sa * drjp);
        }
    } else {
        int jr = k - 4;
        const float* Z = root_z + jr * 1024;
        float rw = __ldg(&root_w[jr * 16 + hd]);
        float ang = thk * rw;
        float ca, sa, rw_eff, u = 0.0f, inv = 1.0f;
        if (use_cayley_schur) {
            u = 0.5f * ang;
            inv = 1.0f / (1.0f + u * u);
            ca = (1.0f - u * u) * inv;
            sa = 2.0f * u * inv;
            rw_eff = rw * inv;
        } else {
            ca = cosf(ang);
            sa = sinf(ang);
            rw_eff = rw;
        }

        scr_x[0][lane] = d_rv;
        #pragma unroll
        for (int c = 0; c < 8; ++c) scr_x[1 + c][lane] = d_rj[c];
        __syncwarp(0xffffffffu);
        float d_ry[9];
        #pragma unroll
        for (int c = 0; c < 9; ++c) d_ry[c] = 0.0f;
        #pragma unroll
        for (int row = 0; row < 32; row += 4) {
            float z0 = __ldg(&Z[(row + 0) * 32 + lane]);
            float z1 = __ldg(&Z[(row + 1) * 32 + lane]);
            float z2 = __ldg(&Z[(row + 2) * 32 + lane]);
            float z3 = __ldg(&Z[(row + 3) * 32 + lane]);
            #pragma unroll
            for (int c = 0; c < 9; ++c) {
                float4 dxv = *reinterpret_cast<const float4*>(&scr_x[c][row]);
                d_ry[c] = fmaf(z0, dxv.x, d_ry[c]);
                d_ry[c] = fmaf(z1, dxv.y, d_ry[c]);
                d_ry[c] = fmaf(z2, dxv.z, d_ry[c]);
                d_ry[c] = fmaf(z3, dxv.w, d_ry[c]);
            }
        }
        scr_x[0][lane] = d_uk;
        __syncwarp(0xffffffffu);
        float d_tyv = 0.0f;
        #pragma unroll
        for (int row = 0; row < 32; row += 4) {
            float4 duv = *reinterpret_cast<const float4*>(&scr_x[0][row]);
            d_tyv = fmaf(__ldg(&Z[(row + 0) * 32 + lane]), duv.x, d_tyv);
            d_tyv = fmaf(__ldg(&Z[(row + 1) * 32 + lane]), duv.y, d_tyv);
            d_tyv = fmaf(__ldg(&Z[(row + 2) * 32 + lane]), duv.z, d_tyv);
            d_tyv = fmaf(__ldg(&Z[(row + 3) * 32 + lane]), duv.w, d_tyv);
        }
        float dthk_lane = 0.0f;
        if (use_cayley_schur) {
            dthk_lane = -0.5f * thk * rw * rw * inv * (d_tyv * tyv_lane);
        }
        float d_ry0_orig = d_ry[0];
        float dtyvp = __shfl_xor_sync(0xffffffffu, d_tyv, 1);
        d_ry[0] += is_odd ? (rw_eff * dtyvp) : (-rw_eff * dtyvp);

        #pragma unroll
        for (int c = 0; c < 9; ++c) {
            float ryp = __shfl_xor_sync(0xffffffffu, ry[c], 1);
            float bry = is_odd ? (-rw_eff * ryp) : (rw_eff * ryp);
            dthk_lane = fmaf(d_ry[c], bry, dthk_lane);
        }
        d_thk = warp_sum32(dthk_lane);

        float d_y_in[9];
        #pragma unroll
        for (int c = 0; c < 9; ++c) {
            float dry = d_ry[c];
            float dryp = __shfl_xor_sync(0xffffffffu, dry, 1);
            d_y_in[c] = is_odd ? (sa * dryp + ca * dry) : (ca * dry - sa * dryp);
        }

        if (d_B_schur != nullptr) {
            float* B_out = d_B_schur + jr * 1024;
            if (use_cayley_schur) {
                float lhs[9];
                #pragma unroll
                for (int c = 0; c < 9; ++c) {
                    float dr = (c == 0) ? d_ry0_orig : d_ry[c];
                    float drp = __shfl_xor_sync(0xffffffffu, dr, 1);
                    lhs[c] = is_odd ? (inv * (u * drp + dr)) : (inv * (dr - u * drp));
                    float yi = y_in[c];
                    float yip = __shfl_xor_sync(0xffffffffu, yi, 1);
                    scr_x[c][lane] = is_odd ? (inv * (-u * yip + yi)) : (inv * (yi + u * yip));
                }
                float alpha_B = is_odd ? (inv * (u * dtyvp + d_tyv)) : (inv * (d_tyv - u * dtyvp));
                float abp = __shfl_xor_sync(0xffffffffu, alpha_B, 1);
                float alpha_B2 = is_odd ? (inv * (u * abp + alpha_B)) : (inv * (alpha_B - u * abp));
                __syncwarp(0xffffffffu);
                for (int col = 0; col < 32; ++col) {
                    float acc = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 9; ++c) acc = fmaf(lhs[c], scr_x[c][col], acc);
                    float tyv_c = __shfl_sync(0xffffffffu, tyv_lane, col);
                    acc = thk * acc + alpha_B2 * scr_x[0][col] + (0.5f * thk) * alpha_B * tyv_c;
                    B_out[lane * 32 + col] += acc;
                }
                __syncwarp(0xffffffffu);
            } else {
                #pragma unroll
                for (int c = 0; c < 9; ++c) {
                    scr_x[c][lane] = d_ry[c];
                    d_x[c][lane] = y_in[c];
                }
                __syncwarp(0xffffffffu);
                int p = lane >> 1;
                int q_off = (lane & 1) * 8;
                float a = thk * __ldg(&root_w[jr * 16 + p]);
                int r0 = 2 * p, r1 = 2 * p + 1;
                float dtyv_0 = __shfl_sync(0xffffffffu, d_tyv, r0);
                float dtyv_1 = __shfl_sync(0xffffffffu, d_tyv, r1);
                float dry0_vec[9], dry1_vec[9];
                #pragma unroll
                for (int c = 0; c < 9; ++c) {
                    dry0_vec[c] = scr_x[c][r0];
                    dry1_vec[c] = scr_x[c][r1];
                }
                #pragma unroll
                for (int qk = 0; qk < 8; ++qk) {
                    int q = q_off + qk;
                    int c0 = 2 * q, c1 = 2 * q + 1;
                    float m00 = 0.0f, m01 = 0.0f, m10 = 0.0f, m11 = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 9; ++c) {
                        float y0 = d_x[c][c0];
                        float y1 = d_x[c][c1];
                        m00 = fmaf(dry0_vec[c], y0, m00);
                        m01 = fmaf(dry0_vec[c], y1, m01);
                        m10 = fmaf(dry1_vec[c], y0, m10);
                        m11 = fmaf(dry1_vec[c], y1, m11);
                    }
                    float b = thk * __ldg(&root_w[jr * 16 + q]);
                    float u_f = 0.5f * (m00 + m11);
                    float v_f = 0.5f * (m01 - m10);
                    float x_f = 0.5f * (m00 - m11);
                    float yv_f = 0.5f * (m01 + m10);
                    float apb = 0.5f * (a + b);
                    float amb = 0.5f * (a - b);
                    float cs1 = cosf(apb), sn1 = -sinf(apb);
                    float cs2 = cosf(amb), sn2 = -sinf(amb);
                    float sm = dev_sinc(amb);
                    float sp = dev_sinc(apb);
                    float mp00 = cs1 * u_f - sn1 * v_f;
                    float mp01 = cs1 * v_f + sn1 * u_f;
                    float mm00 = cs2 * x_f + sn2 * yv_f;
                    float mm01 = cs2 * yv_f - sn2 * x_f;
                    float g00 = thk * (sm * mp00 + sp * mm00);
                    float g01 = thk * (sm * mp01 + sp * mm01);
                    float g10 = thk * (-sm * mp01 + sp * mm01);
                    float g11 = thk * (sm * mp00 - sp * mm00);
                    float ry0_c0 = __shfl_sync(0xffffffffu, ry[0], c0);
                    float ry0_c1 = __shfl_sync(0xffffffffu, ry[0], c1);
                    B_out[r0 * 32 + c0] += g00 + dtyv_0 * ry0_c0;
                    B_out[r0 * 32 + c1] += g01 + dtyv_0 * ry0_c1;
                    B_out[r1 * 32 + c0] += g10 + dtyv_1 * ry0_c0;
                    B_out[r1 * 32 + c1] += g11 + dtyv_1 * ry0_c1;
                }
                __syncwarp(0xffffffffu);
            }
        }

        #pragma unroll
        for (int c = 0; c < 9; ++c) scr_x[c][lane] = d_y_in[c];
        __syncwarp(0xffffffffu);
        float dx_out[9];
        #pragma unroll
        for (int c = 0; c < 9; ++c) dx_out[c] = 0.0f;
        #pragma unroll
        for (int col = 0; col < 32; col += 4) {
            float z0 = __ldg(&Z[lane * 32 + col + 0]);
            float z1 = __ldg(&Z[lane * 32 + col + 1]);
            float z2 = __ldg(&Z[lane * 32 + col + 2]);
            float z3 = __ldg(&Z[lane * 32 + col + 3]);
            #pragma unroll
            for (int c = 0; c < 9; ++c) {
                float4 dv4 = *reinterpret_cast<const float4*>(&scr_x[c][col]);
                dx_out[c] = fmaf(z0, dv4.x, dx_out[c]);
                dx_out[c] = fmaf(z1, dv4.y, dx_out[c]);
                dx_out[c] = fmaf(z2, dv4.z, dx_out[c]);
                dx_out[c] = fmaf(z3, dv4.w, dx_out[c]);
            }
        }
        #pragma unroll
        for (int c = 0; c < 9; ++c) d_x[c][lane] = dx_out[c];
        __syncwarp(0xffffffffu);
    }

    if (k < 4 && use_josephson_snap) {
        float d_jac_factor = 0.0f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            d_jac_factor = fmaf(d_dtheta[l], dtheta_raw[l], d_jac_factor);
            d_dtheta[l] = jac_factor * d_dtheta[l];
        }
        float d_thk_raw = d_thk * jac_factor + d_jac_factor * (8.0f * kappa_ek * sin8);
        float d_kappa_ek = -d_thk * (0.125f * sin8) - d_jac_factor * cos8;
        if (lane == 0) {
            float inv1p = 1.0f / (1.0f + lam_kk);
            d_eta_crys[k] += d_kappa_ek * 0.95f * (lam_kk * inv1p) * (0.5f * r_eta * r_eta * r_eta);
            d_lam_cur_diag[k] += d_kappa_ek * 0.95f * s_eta * (inv1p * inv1p);
        }
        d_thk = d_thk_raw;
    }

    if (use_bilinear) {
        float db_l = 0.0f;
        if (lane < 8) {
            int l = lane;
            float phkl = __ldg(&phi[k * 8 + l]);
            float ml = m_vec[l];
            float term = ml * d_thk + d_dtheta[l];
            d_phi[k * 8 + l] += beta_t * term;
            d_m[l] += beta_t * phkl * d_thk;
            db_l = phkl * term;
        }
        float db_s = warp_sum32(db_l);
        if (lane == 0) d_beta_t += db_s;
        __syncwarp(0xffffffffu);
    } else {
        if (lane == 0) {
            float alk = __ldg(&alpha[k]);
            float term = m_vec[k] * d_thk + d_dtheta[k];
            d_alpha[k] += beta_t * term;
            d_m[k] += beta_t * alk * d_thk;
            d_beta_t += alk * term;
        }
        __syncwarp(0xffffffffu);
    }

    float d_ek = gate_base * d_rho_k + dgate * d_drho[k];
    float d_gb = ek * d_rho_k;
    float d_dgb = ek * d_drho[k];
    if (use_bilinear) {
        float deg_ds = sig_e * (1.0f - sig_e);
        float s_de = 0.0f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) s_de += __ldg(&psi[k * 8 + l]) * d_drho[l];
        d_gb += beta_t * deg_ds * s_de;
        float deg_ds2 = deg_ds * (1.0f - 2.0f * sig_e);
        float d_ze = beta_t * deg_ds * d_ek + beta_t * gate_base * deg_ds2 * s_de;
        if (lane == 0) {
            d_beta_t += sig_e * d_ek + gate_base * deg_ds * s_de;
            d_erase_logit[k] += d_ze;
        }
        if (lane < 8) {
            int l = lane;
            float pskl = __ldg(&psi[k * 8 + l]);
            d_psi[k * 8 + l] += d_ze * m_vec[l] + beta_t * gate_base * deg_ds * d_drho[l];
            d_m[l] += d_ze * pskl;
        }
        __syncwarp(0xffffffffu);
    } else {
        if (lane == 0) {
            d_beta_t += sig_e * d_ek;
            d_erase_logit[k] += beta_t * sig_e * (1.0f - sig_e) * d_ek;
        }
        __syncwarp(0xffffffffu);
    }

    float mk = m_vec[k];
    float th = tanhf(mk);
    float dth = 1.0f - th * th;
    if (use_u1_sinks) {
        float pcb = __ldg(&p_cb[k * D_STATE + lane]);
        float sig_c_der = sig_c * (1.0f - sig_c);
        float sig_c_der2 = sig_c_der * (1.0f - 2.0f * sig_c);
        float d_sig_c = 0.25f * d_gb;
        float d_dsig_c = 0.25f * d_dgb;
        float d_sc = sig_c_der * d_sig_c + sig_c_der2 * d_dot * d_dsig_c;
        float d_ddot = sig_c_der * d_dsig_c;

        float d_peff_tot = d_peff + (0.125f * d_sc) * pcb;
        float d_dp_tot = d_dp + (0.125f * d_ddot) * pcb;
        d_p_anc[k * D_STATE + lane] += d_peff_tot;
        d_p_cb[k * D_STATE + lane] += (0.125f * d_sc) * p_eff + (0.125f * d_ddot) * dp + (0.5f * th) * d_peff_tot + (0.5f * dth) * d_dp_tot;
        float dot_pe_pcb = warp_sum32(d_peff_tot * pcb);
        float dot_dp_pcb = warp_sum32(d_dp_tot * pcb);
        if (lane == 0) {
            d_c_cb[k] += d_sc;
            float d_th = 0.5f * dot_pe_pcb + 1.5f * th * d_gb + 1.5f * dth * d_dgb;
            float d_dth = 0.5f * dot_dp_pcb + 1.5f * th * d_dgb;
            d_m[k] += dth * d_th - 2.0f * th * dth * d_dth;
        }
    } else {
        d_p_anc[k * D_STATE + lane] += d_peff;
        if (lane == 0) {
            float d_th = 2.0f * th * d_gb + 2.0f * dth * d_dgb;
            float d_dth = 2.0f * th * d_dgb;
            d_m[k] += dth * d_th - 2.0f * th * dth * d_dth;
        }
    }
    __syncwarp(0xffffffffu);
}

// ------------------------------------------------------------------------------
// Op 1: Persistent Multi-Head Snap Cabinet Forward + Backward Kernels
// ------------------------------------------------------------------------------

struct alignas(16) StateCkpt {
    float mu_slots[8][8];       // 256 B
    float lam_slots[8][36];     // 1152 B
    float g_bar[8][8];          // 256 B
    float v_prev[32];           // 128 B
    float jac_prev[32][8];      // 1024 B
    float d_prev_st[8];         // 32 B
    float lam_last[36];         // 144 B
    int started;                // 4 B
    int last_valid_t;           // 4 B
    int pad[2];                 // 8 B -> 3008 B
};

struct alignas(16) FwdShared {
    StateCkpt cur;
    float lam_p_raw[8][8];
    float lam_p[8][8];
    float lam_upd[8][8];
    float L[8][8];
    float P[8][8];
    float tmp[8][8];
    float mu_cur[8];
    float mu_pr[8];
    float mu_gn[8];
    float delta[8];
    float rhs[8];
    float g_hat[8];
    float g_bar_prev[8];
    float stage_x[9][32];
    float xattn_scr[856];
    float r_t[8];
    float lam_cur_diag[4];
    float lam_last_diag[4];
};

__device__ __forceinline__ void eval_phase1_gn(
    int bh, int t, int T, int n_iters,
    int use_u1_sinks, int use_mid_xattn, int use_vec_riccati, int use_congruent_decay,
    int use_cayley_schur, int use_josephson_snap, int use_bilinear, int control_mode,
    int has_beta, float gamma_prior, float lambda_eq, float damping,
    const float* __restrict__ v_seq,
    const float* __restrict__ v0_seq,
    const float* __restrict__ alpha,
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    const float* __restrict__ beta,
    const float* __restrict__ torus_theta,
    const float* __restrict__ root_z,
    const float* __restrict__ root_w,
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    float gamma_attn,
    const float* __restrict__ theta_q,
    const float* __restrict__ eta_crys,
    const float mu_slots[8][8],
    const float lam_slots[8][36],
    const float g_bar[8][8],
    const float v_prev[32],
    const float jac_prev[32][8],
    const float d_prev_st[8],
    const float lam_last_diag[4],
    int last_valid_t_in,
    float lam_p_raw[8][8],
    float lam_p[8][8],
    float lam_upd[8][8],
    float L_buf[8][8],
    float P_buf[8][8],
    float tmp_buf[8][8],
    float mu_pr[8],
    float mu_gn[8],
    float delta[8],
    float rhs[8],
    float g_hat[8],
    float g_bar_prev[8],
    float stage_x[9][32],
    float* xattn_scr,
    float* __restrict__ g_bar_out,
    float* __restrict__ mu_gn_hist,
    int tid
) {
    int warp = tid >> 5;
    int lane = tid & 31;
    int bt_idx = bh * T + t;
    float beta_t = has_beta ? beta[bt_idx] : 1.0f;

    if (tid < 36) {
        int r, c;
        sym_rc(tid, r, c);
        float acc = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) acc = fmaf(d_prev_st[d], lam_slots[d][tid], acc);
        lam_p_raw[r][c] = acc;
        lam_p_raw[c][r] = acc;
    }
    if (tid < 8) {
        float mp = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) mp = fmaf(d_prev_st[d], mu_slots[d][tid], mp);
        mu_pr[tid] = mp;
        mu_gn[tid] = mp;
    }
    __syncthreads();

    if (warp == 0) {
        if (control_mode) {
            if (lane < 8) {
                float rg = 0.0f;
                for (int d = 0; d < 32; ++d) rg = fmaf(jac_prev[d][lane], v_seq[bt_idx * 32 + d] - v_prev[d], rg);
                rhs[lane] = rg;
                float gbp = 0.0f;
                #pragma unroll
                for (int sl = 0; sl < 8; ++sl) gbp = fmaf(d_prev_st[sl], g_bar[sl][lane], gbp);
                g_bar_prev[lane] = gbp;
            }
            float nsq = warp_sum32((lane < 8) ? (rhs[lane] * rhs[lane]) : 0.0f);
            float nrm = sqrtf(nsq);
            float denom = (nrm > 1e-6f) ? nrm : 1e-6f;
            if (lane < 8) g_hat[lane] = rhs[lane] / denom;
            float cos_g = warp_sum32((lane < 8) ? (g_bar_prev[lane] * g_hat[lane]) : 0.0f);
            float diff = cos_g - 0.35f;
            float lam_coh = (diff > 0.0f) ? expf(-2.5f * diff) : 1.0f;
            if (lane < 8) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float ge = (lane == j) ? gamma_prior : 0.0f;
                    lam_p[lane][j] = ge + lam_coh * (lam_p_raw[lane][j] - ge);
                }
            }
            if (g_bar_out != nullptr && lane < 8) {
                float diff_g = 0.3f * (g_hat[lane] - g_bar_prev[lane]);
                #pragma unroll
                for (int sl = 0; sl < 8; ++sl) g_bar_out[sl * 8 + lane] = g_bar[sl][lane] + d_prev_st[sl] * diff_g;
            }
        } else if (use_congruent_decay) {
            warp_congruent_fwd(lam_p_raw, theta_q, lambda_eq, lam_p, lane);
        } else if (use_vec_riccati) {
            warp_riccati_fwd(lam_p_raw, theta_q, beta_t, lam_p, L_buf, P_buf, lane);
        } else {
            if (lane < 8) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) lam_p[lane][j] = 0.5f * (lam_p_raw[lane][j] + lam_p_raw[j][lane]);
            }
        }
    }
    __syncthreads();

    int eff_iters = (last_valid_t_in >= 0) ? n_iters : 1;
    if (eff_iters == 1) {
        if (tid < 64) {
            int r = tid >> 3, c = tid & 7;
            float s = 0.0f;
            for (int d = 0; d < 32; ++d) s = fmaf(jac_prev[d][r], jac_prev[d][c], s);
            tmp_buf[r][c] = lam_p[r][c] + beta_t * s;
        }
        if (tid < 8) {
            float s = 0.0f;
            for (int d = 0; d < 32; ++d) s = fmaf(jac_prev[d][tid], v_seq[bt_idx * 32 + d] - v_prev[d], s);
            rhs[tid] = beta_t * s;
        }
        __syncthreads();
        if (warp == 0) {
            if (lane < 8) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float sym = 0.5f * (tmp_buf[lane][j] + tmp_buf[j][lane]);
                    lam_upd[lane][j] = sym;
                    P_buf[lane][j] = sym + ((lane == j) ? damping : 0.0f);
                }
            }
            __syncwarp(0xffffffffu);
            warp_chol8(P_buf, L_buf, lane);
            warp_chol8_solve_vec(L_buf, rhs, delta, lane);
        }
        __syncthreads();
    } else {
        int bp_idx = bh * T + last_valid_t_in;
        for (int it = 0; it < eff_iters; ++it) {
            if (mu_gn_hist != nullptr && tid < 8) mu_gn_hist[it * 8 + tid] = mu_gn[tid];
            __syncthreads();
            if (it == 0) {
                if (tid < 32) stage_x[0][tid] = v_prev[tid];
                for (int idx = tid; idx < 256; idx += 128) {
                    stage_x[1 + (idx & 7)][idx >> 3] = jac_prev[idx >> 3][idx & 7];
                }
            } else {
                if (warp == 0) {
                    stage_x[0][lane] = v0_seq[bp_idx * 32 + lane];
                    for (int c = 1; c <= 8; ++c) stage_x[c][lane] = 0.0f;
                    __syncwarp(0xffffffffu);
                    for (int k = 0; k < 8; ++k) {
                        if (k == 4 && use_mid_xattn) {
                            warp_xattn_fwd(stage_x, mu_slots, w_q, w_k, w_v, gamma_attn, xattn_scr, lane);
                        }
                        monoid_stage_fwd_one(
                            k, stage_x, mu_gn, lam_last_diag,
                            alpha + bp_idx * 8, erase_logit + bp_idx * 8, p_anc + bp_idx * 256,
                            use_u1_sinks ? (c_cb + bp_idx * 8) : nullptr,
                            use_u1_sinks ? (p_cb + bp_idx * 256) : nullptr,
                            use_bilinear ? (phi + bp_idx * 64) : nullptr,
                            use_bilinear ? (psi + bp_idx * 64) : nullptr,
                            has_beta ? beta[bp_idx] : 1.0f,
                            torus_theta, root_z, root_w, eta_crys,
                            use_u1_sinks, use_bilinear, use_cayley_schur, use_josephson_snap, lane
                        );
                    }
                }
            }
            __syncthreads();
            if (tid < 64) {
                int r = tid >> 3, c = tid & 7;
                float s = 0.0f;
                for (int d = 0; d < 32; ++d) s = fmaf(stage_x[1 + r][d], stage_x[1 + c][d], s);
                tmp_buf[r][c] = lam_p[r][c] + beta_t * s;
            }
            if (tid < 8) {
                float s = 0.0f;
                for (int d = 0; d < 32; ++d) s = fmaf(stage_x[1 + tid][d], v_seq[bt_idx * 32 + d] - stage_x[0][d], s);
                float pr = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) pr = fmaf(lam_p[tid][j], mu_gn[j] - mu_pr[j], pr);
                rhs[tid] = beta_t * s - pr;
            }
            __syncthreads();
            if (warp == 0) {
                if (lane < 8) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        P_buf[lane][j] = 0.5f * (tmp_buf[lane][j] + tmp_buf[j][lane]) + ((lane == j) ? damping : 0.0f);
                    }
                }
                __syncwarp(0xffffffffu);
                warp_chol8(P_buf, L_buf, lane);
                warp_chol8_solve_vec(L_buf, rhs, delta, lane);
                if (lane < 8) mu_gn[lane] += delta[lane];
            }
            __syncthreads();
        }
        if (mu_gn_hist != nullptr && tid < 8) mu_gn_hist[eff_iters * 8 + tid] = mu_gn[tid];
        __syncthreads();
        if (warp == 0) {
            stage_x[0][lane] = v0_seq[bp_idx * 32 + lane];
            for (int c = 1; c <= 8; ++c) stage_x[c][lane] = 0.0f;
            __syncwarp(0xffffffffu);
            for (int k = 0; k < 8; ++k) {
                if (k == 4 && use_mid_xattn) {
                    warp_xattn_fwd(stage_x, mu_slots, w_q, w_k, w_v, gamma_attn, xattn_scr, lane);
                }
                monoid_stage_fwd_one(
                    k, stage_x, mu_gn, lam_last_diag,
                    alpha + bp_idx * 8, erase_logit + bp_idx * 8, p_anc + bp_idx * 256,
                    use_u1_sinks ? (c_cb + bp_idx * 8) : nullptr,
                    use_u1_sinks ? (p_cb + bp_idx * 256) : nullptr,
                    use_bilinear ? (phi + bp_idx * 64) : nullptr,
                    use_bilinear ? (psi + bp_idx * 64) : nullptr,
                    has_beta ? beta[bp_idx] : 1.0f,
                    torus_theta, root_z, root_w, eta_crys,
                    use_u1_sinks, use_bilinear, use_cayley_schur, use_josephson_snap, lane
                );
            }
        }
        __syncthreads();
        if (tid < 64) {
            int r = tid >> 3, c = tid & 7;
            float s = 0.0f;
            for (int d = 0; d < 32; ++d) s = fmaf(stage_x[1 + r][d], stage_x[1 + c][d], s);
            tmp_buf[r][c] = lam_p[r][c] + beta_t * s;
        }
        __syncthreads();
        if (tid < 64) {
            int r = tid >> 3, c = tid & 7;
            lam_upd[r][c] = 0.5f * (tmp_buf[r][c] + tmp_buf[c][r]);
        }
        if (tid < 8) delta[tid] = mu_gn[tid] - mu_pr[tid];
        __syncthreads();
    }
}

__device__ __forceinline__ void save_ckpt(const StateCkpt& src, StateCkpt* dst, int tid) {
    const float* sp = reinterpret_cast<const float*>(&src);
    float* dp = reinterpret_cast<float*>(dst);
    int n_words = (int)(sizeof(StateCkpt) / sizeof(float));
    for (int idx = tid; idx < n_words; idx += 128) dp[idx] = sp[idx];
}

__device__ __forceinline__ void load_ckpt(const StateCkpt* src, StateCkpt& dst, int tid) {
    const float* sp = reinterpret_cast<const float*>(src);
    float* dp = reinterpret_cast<float*>(&dst);
    int n_words = (int)(sizeof(StateCkpt) / sizeof(float));
    for (int idx = tid; idx < n_words; idx += 128) dp[idx] = sp[idx];
}

extern "C" __global__ void cabinet_fwd_kernel(
    int B, int H_cab, int T, int ckpt_stride, int num_chunks, int n_iters,
    int use_u1_sinks, int use_mid_xattn, int use_vec_riccati, int use_congruent_decay,
    int use_cayley_schur, int use_josephson_snap, int use_bilinear, int control_mode,
    int has_beta, int has_init_state, int save_ckpt_flag,
    float gamma_prior, float lambda_eq, float damping,
    const float* __restrict__ v_seq,
    const float* __restrict__ v0_seq,
    const float* __restrict__ alpha,
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    const float* __restrict__ beta,
    const float* __restrict__ route_st,
    const unsigned char* __restrict__ valid_blk,
    const float* __restrict__ torus_theta,
    const float* __restrict__ root_z,
    const float* __restrict__ root_w,
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    const float* __restrict__ gamma_attn_arr,
    const float* __restrict__ theta_q,
    const float* __restrict__ eta_crys,
    const float* __restrict__ mu_slots_0,
    const float* __restrict__ lam_slots_0,
    const float* __restrict__ g_bar_0,
    const float* __restrict__ v_prev_0,
    const float* __restrict__ jac_prev_0,
    const float* __restrict__ d_prev_st_0,
    const float* __restrict__ lam_last_0,
    const unsigned char* __restrict__ started_0,
    float* __restrict__ v_hat_seq,
    float* __restrict__ v_last_out,
    float* __restrict__ jac_last_out,
    float* __restrict__ lam_last_out,
    float* __restrict__ mu_slots_T,
    float* __restrict__ lam_slots_T,
    float* __restrict__ g_bar_T,
    float* __restrict__ v_prev_T,
    float* __restrict__ jac_prev_T,
    float* __restrict__ d_prev_st_T,
    unsigned char* __restrict__ started_T,
    int* __restrict__ last_valid_t_out,
    StateCkpt* __restrict__ ckpt_buf
) {
    int bh = blockIdx.x;
    if (bh >= B * H_cab) return;
    int b = bh / H_cab;
    int h = bh - b * H_cab;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    const float* torus_h = torus_theta + h * 64;
    const float* root_z_h = root_z + h * 4096;
    const float* root_w_h = root_w + h * 64;
    const float* w_q_h = w_q + h * 512;
    const float* w_k_h = w_k + h * 128;
    const float* w_v_h = w_v + h * 256;
    float gamma_attn_h = gamma_attn_arr[h];
    const float* theta_q_h = theta_q + h * 8;
    const float* eta_crys_h = eta_crys + h * 4;

    __shared__ FwdShared S;

    if (!has_init_state) {
        if (tid < 64) {
            S.cur.mu_slots[tid >> 3][tid & 7] = 0.0f;
            S.cur.g_bar[tid >> 3][tid & 7] = 0.0f;
        }
        for (int idx = tid; idx < 8 * 36; idx += 128) {
            int d = idx / 36, s = idx % 36, r, c;
            sym_rc(s, r, c);
            S.cur.lam_slots[d][s] = (r == c) ? gamma_prior : 0.0f;
        }
        if (tid < 32) S.cur.v_prev[tid] = 0.0f;
        for (int idx = tid; idx < 256; idx += 128) S.cur.jac_prev[idx >> 3][idx & 7] = 0.0f;
        if (tid < 8) S.cur.d_prev_st[tid] = 0.0f;
        if (tid < 36) {
            int r, c;
            sym_rc(tid, r, c);
            S.cur.lam_last[tid] = (r == c) ? gamma_prior : 0.0f;
        }
        if (tid == 0) { S.cur.started = 0; S.cur.last_valid_t = -1; }
    } else {
        if (tid < 64) {
            S.cur.mu_slots[tid >> 3][tid & 7] = mu_slots_0[bh * 64 + tid];
            S.cur.g_bar[tid >> 3][tid & 7] = g_bar_0[bh * 64 + tid];
        }
        for (int idx = tid; idx < 8 * 36; idx += 128) {
            int d = idx / 36, s = idx % 36, r, c;
            sym_rc(s, r, c);
            int base = bh * 512 + d * 64;
            S.cur.lam_slots[d][s] = 0.5f * (lam_slots_0[base + r * 8 + c] + lam_slots_0[base + c * 8 + r]);
        }
        if (tid < 32) S.cur.v_prev[tid] = v_prev_0[bh * 32 + tid];
        for (int idx = tid; idx < 256; idx += 128) S.cur.jac_prev[idx >> 3][idx & 7] = jac_prev_0[bh * 256 + idx];
        if (tid < 8) S.cur.d_prev_st[tid] = d_prev_st_0[bh * 8 + tid];
        if (tid < 36) {
            int r, c;
            sym_rc(tid, r, c);
            S.cur.lam_last[tid] = 0.5f * (lam_last_0[bh * 64 + r * 8 + c] + lam_last_0[bh * 64 + c * 8 + r]);
        }
        if (tid == 0) {
            S.cur.started = (started_0[bh] != 0) ? 1 : 0;
            S.cur.last_valid_t = -1;
        }
    }
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        if (save_ckpt_flag && (t % ckpt_stride) == 0) save_ckpt(S.cur, &ckpt_buf[bh * num_chunks + (t / ckpt_stride)], tid);
        __syncthreads();

        int bt_idx = bh * T + t;
        int val = (valid_blk[b * T + t] != 0) ? 1 : 0;
        if (!val) {
            if (tid < 32) v_hat_seq[bt_idx * 32 + tid] = v_seq[bt_idx * 32 + tid];
            __syncthreads();
            continue;
        }

        if (S.cur.started) {
            if (tid < 4) S.lam_last_diag[tid] = S.cur.lam_last[sym_idx(tid, tid)];
            __syncthreads();
            eval_phase1_gn(
                bh, t, T, n_iters,
                use_u1_sinks, use_mid_xattn, use_vec_riccati, use_congruent_decay,
                use_cayley_schur, use_josephson_snap, use_bilinear, control_mode,
                has_beta, gamma_prior, lambda_eq, damping,
                v_seq, v0_seq, alpha, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta,
                torus_h, root_z_h, root_w_h, w_q_h, w_k_h, w_v_h, gamma_attn_h, theta_q_h, eta_crys_h,
                S.cur.mu_slots, S.cur.lam_slots, S.cur.g_bar, S.cur.v_prev, S.cur.jac_prev, S.cur.d_prev_st,
                S.lam_last_diag, S.cur.last_valid_t,
                S.lam_p_raw, S.lam_p, S.lam_upd, S.L, S.P, S.tmp,
                S.mu_pr, S.mu_gn, S.delta, S.rhs, S.g_hat, S.g_bar_prev,
                S.stage_x, S.xattn_scr, &S.cur.g_bar[0][0], nullptr, tid
            );
            if (tid < 64) {
                int d = tid >> 3, k = tid & 7;
                S.cur.mu_slots[d][k] += S.cur.d_prev_st[d] * S.delta[k];
            }
            for (int idx = tid; idx < 8 * 36; idx += 128) {
                int d = idx / 36, s = idx % 36, r, c;
                sym_rc(s, r, c);
                S.cur.lam_slots[d][s] += S.cur.d_prev_st[d] * (S.lam_upd[r][c] - S.lam_p_raw[r][c]);
            }
            __syncthreads();
        }

        if (tid < 8) S.r_t[tid] = route_st[bt_idx * 8 + tid];
        __syncthreads();
        if (tid < 8) {
            float mc = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) mc = fmaf(S.r_t[d], S.cur.mu_slots[d][tid], mc);
            S.mu_cur[tid] = mc;
        }
        if (tid < 36) {
            float lc = 0.0f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) lc = fmaf(S.r_t[d], S.cur.lam_slots[d][tid], lc);
            S.cur.lam_last[tid] = lc;
        }
        __syncthreads();
        if (tid < 4) S.lam_cur_diag[tid] = S.cur.lam_last[sym_idx(tid, tid)];
        __syncthreads();

        if (warp == 0) {
            S.stage_x[0][lane] = v0_seq[bt_idx * 32 + lane];
            for (int c = 1; c <= 8; ++c) S.stage_x[c][lane] = 0.0f;
            __syncwarp(0xffffffffu);
            for (int k = 0; k < 8; ++k) {
                if (k == 4 && use_mid_xattn) {
                    warp_xattn_fwd(S.stage_x, S.cur.mu_slots, w_q_h, w_k_h, w_v_h, gamma_attn_h, S.xattn_scr, lane);
                }
                monoid_stage_fwd_one(
                    k, S.stage_x, S.mu_cur, S.lam_cur_diag,
                    alpha + bt_idx * 8, erase_logit + bt_idx * 8, p_anc + bt_idx * 256,
                    use_u1_sinks ? (c_cb + bt_idx * 8) : nullptr,
                    use_u1_sinks ? (p_cb + bt_idx * 256) : nullptr,
                    use_bilinear ? (phi + bt_idx * 64) : nullptr,
                    use_bilinear ? (psi + bt_idx * 64) : nullptr,
                    has_beta ? beta[bt_idx] : 1.0f,
                    torus_h, root_z_h, root_w_h, eta_crys_h,
                    use_u1_sinks, use_bilinear, use_cayley_schur, use_josephson_snap, lane
                );
            }
        }
        __syncthreads();

        if (tid < 32) {
            float vh = S.stage_x[0][tid];
            S.cur.v_prev[tid] = vh;
            v_hat_seq[bt_idx * 32 + tid] = vh;
        }
        for (int idx = tid; idx < 256; idx += 128) S.cur.jac_prev[idx >> 3][idx & 7] = S.stage_x[1 + (idx & 7)][idx >> 3];
        if (tid < 8) S.cur.d_prev_st[tid] = S.r_t[tid];
        if (tid == 0) { S.cur.started = 1; S.cur.last_valid_t = t; }
        __syncthreads();
    }

    if (tid < 32) {
        float vp = S.cur.v_prev[tid];
        v_last_out[bh * 32 + tid] = vp;
        v_prev_T[bh * 32 + tid] = vp;
    }
    for (int idx = tid; idx < 256; idx += 128) {
        float jp = S.cur.jac_prev[idx >> 3][idx & 7];
        jac_last_out[bh * 256 + idx] = jp;
        jac_prev_T[bh * 256 + idx] = jp;
    }
    if (tid < 64) {
        int r = tid >> 3, c = tid & 7;
        lam_last_out[bh * 64 + tid] = S.cur.lam_last[sym_idx(r, c)];
        mu_slots_T[bh * 64 + tid] = S.cur.mu_slots[r][c];
        g_bar_T[bh * 64 + tid] = S.cur.g_bar[r][c];
    }
    for (int idx = tid; idx < 512; idx += 128) {
        int d = idx >> 6, rem_v = idx & 63, r = rem_v >> 3, c = rem_v & 7;
        lam_slots_T[bh * 512 + idx] = S.cur.lam_slots[d][sym_idx(r, c)];
    }
    if (tid < 8) d_prev_st_T[bh * 8 + tid] = S.cur.d_prev_st[tid];
    if (tid == 0) {
        started_T[bh] = (S.cur.started != 0) ? 1 : 0;
        last_valid_t_out[bh] = S.cur.last_valid_t;
    }
}

struct alignas(16) StepTapeLight {
    float v_prev_in[32];      // 128 B
    float jac_prev_in[32][8]; // 1024 B
    float d_prev_st_in[8];    // 32 B
    float delta[8];           // 32 B
    float lam_upd[36];        // 144 B
    float lam_last_diag[4];   // 16 B
    int started_in;           // 4 B
    int cont;                 // 4 B
    int valid;                // 4 B
    int last_valid_t_in;      // 4 B -> 1392 B
};

struct alignas(16) BwdFixed {
    union {
        struct {
            StateCkpt rep;         // 3008 B
            float stage_x[9][32];  // 1152 B -> 4160 B
            float xattn_pad[856];  // 3424 B -> 7584 B
        } r;
        struct {
            float stage_x0[32];                // 128 B
            float stage_x_4_to_7[4][9][32];    // 4608 B
            float stage_x_mid[9][32];          // 1152 B
            float d_x[9][32];                  // 1152 B
            float scr_x[9][32];                // 1152 B -> 8192 B
        } m;
    } u; // 8192 B
    float d_mu_slots[8][8];      // 256 B
    float d_lam_slots[8][36];    // 1152 B
    float d_v_prev[32];          // 128 B
    float d_jac_prev[32][8];     // 1024 B
    float d_d_prev_st[8];        // 32 B
    float d_r_t[8];              // 32 B -> 2624 B
    float lam_A[8][8];           // 256 B
    float lam_B[8][8];           // 256 B
    float lam_C[8][8];           // 256 B
    float lam_D[8][8];           // 256 B
    float lam_L[8][8];           // 256 B
    float lam_P[8][8];           // 256 B -> 1536 B
    float mu_cur[8];             // 32 B
    float d_mu_cur[8];           // 32 B
    float r_t[8];                // 32 B
    float mu_post[8][8];         // 256 B
    float vec_a[8], vec_b[8], vec_c[8], vec_d[8]; // 128 B
    float d_theta_q_loc[8];      // 32 B
    float d_eta_crys_loc[4];     // 16 B
    float d_lam_cur_diag[4];     // 16 B
    float d_lam_last_diag[4];    // 16 B
    float d_gamma_attn_loc;      // 4 B
    float d_beta_tmp;            // 4 B
    float pad_f[2];              // 8 B -> 576 B; total = 12928 B
};

__device__ __forceinline__ void monoid_bwd_phase3(
    int bh, int bt_idx,
    const float m_vec[8],
    const float mu_slots_xattn[8][8],
    const float lam_cur_diag[4],
    int use_u1_sinks, int use_mid_xattn, int use_bilinear,
    int use_cayley_schur, int use_josephson_snap, int has_beta,
    const float* __restrict__ v0_seq,
    const float* __restrict__ alpha,
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    const float* __restrict__ beta,
    const float* __restrict__ torus_h,
    const float* __restrict__ root_z_h,
    const float* __restrict__ root_w_h,
    const float* __restrict__ w_q_h,
    const float* __restrict__ w_k_h,
    const float* __restrict__ w_v_h,
    float gamma_attn_h,
    const float* __restrict__ eta_crys_h,
    BwdFixed& F,
    float* __restrict__ d_v0_seq,
    float* __restrict__ d_alpha,
    float* __restrict__ d_erase_logit,
    float* __restrict__ d_p_anc,
    float* __restrict__ d_c_cb,
    float* __restrict__ d_p_cb,
    float* __restrict__ d_phi,
    float* __restrict__ d_psi,
    float* __restrict__ d_beta,
    float* __restrict__ d_torus_bh,
    float* __restrict__ d_B_schur_bh,
    float* __restrict__ d_wq_bh,
    float* __restrict__ d_wk_bh,
    float* __restrict__ d_wv_bh,
    float d_m_out[8],
    float d_lam_diag_out[4],
    float& d_beta_acc,
    int lane
) {
    const float* al_p = alpha + bt_idx * 8;
    const float* el_p = erase_logit + bt_idx * 8;
    const float* pa_p = p_anc + bt_idx * 256;
    const float* ccb_p = use_u1_sinks ? (c_cb + bt_idx * 8) : nullptr;
    const float* pcb_p = use_u1_sinks ? (p_cb + bt_idx * 256) : nullptr;
    const float* phi_p = use_bilinear ? (phi + bt_idx * 64) : nullptr;
    const float* psi_p = use_bilinear ? (psi + bt_idx * 64) : nullptr;
    float bt = has_beta ? beta[bt_idx] : 1.0f;
    float* x_scr = reinterpret_cast<float*>(&F.u.m.stage_x_4_to_7[1][0][0]);

    float v0_val = v0_seq[bt_idx * 32 + lane];
    F.u.m.stage_x0[lane] = v0_val;
    F.u.m.scr_x[0][lane] = v0_val;
    for (int c = 1; c <= 8; ++c) F.u.m.scr_x[c][lane] = 0.0f;
    __syncwarp(0xffffffffu);

    for (int k = 0; k < 8; ++k) {
        if (k == 4) {
            for (int c = 0; c < 9; ++c) F.u.m.stage_x_4_to_7[0][c][lane] = F.u.m.scr_x[c][lane];
            __syncwarp(0xffffffffu);
            if (use_mid_xattn) {
                for (int c = 0; c < 9; ++c) F.u.m.stage_x_mid[c][lane] = F.u.m.scr_x[c][lane];
                __syncwarp(0xffffffffu);
                warp_xattn_fwd(F.u.m.stage_x_mid, mu_slots_xattn, w_q_h, w_k_h, w_v_h, gamma_attn_h, x_scr, lane);
                for (int c = 0; c < 9; ++c) F.u.m.scr_x[c][lane] = F.u.m.stage_x_mid[c][lane];
                __syncwarp(0xffffffffu);
            }
        } else if (k >= 5) {
            for (int c = 0; c < 9; ++c) F.u.m.stage_x_4_to_7[k - 4][c][lane] = F.u.m.scr_x[c][lane];
            __syncwarp(0xffffffffu);
        }
        monoid_stage_fwd_one(
            k, F.u.m.scr_x, m_vec, lam_cur_diag,
            al_p, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
            torus_h, root_z_h, root_w_h, eta_crys_h,
            use_u1_sinks, use_bilinear, use_cayley_schur, use_josephson_snap, lane
        );
    }

    float* dal_p = d_alpha + bt_idx * 8;
    float* del_p = d_erase_logit + bt_idx * 8;
    float* dpa_p = d_p_anc + bt_idx * 256;
    float* dccb_p = use_u1_sinks ? (d_c_cb + bt_idx * 8) : nullptr;
    float* dpcb_p = use_u1_sinks ? (d_p_cb + bt_idx * 256) : nullptr;
    float* dphi_p = use_bilinear ? (d_phi + bt_idx * 64) : nullptr;
    float* dpsi_p = use_bilinear ? (d_psi + bt_idx * 64) : nullptr;

    for (int k = 7; k >= 4; --k) {
        const float (*xin)[32] = (k == 4 && use_mid_xattn) ? F.u.m.stage_x_mid : F.u.m.stage_x_4_to_7[k - 4];
        monoid_stage_bwd_one(
            k, xin, F.u.m.d_x, F.u.m.scr_x, m_vec, lam_cur_diag,
            al_p, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
            torus_h, root_z_h, root_w_h, eta_crys_h,
            use_u1_sinks, use_bilinear, use_cayley_schur, use_josephson_snap,
            d_m_out, dal_p, del_p, dpa_p, dccb_p, dpcb_p, dphi_p, dpsi_p, d_beta_acc,
            d_torus_bh, d_B_schur_bh, F.d_eta_crys_loc, d_lam_diag_out, lane
        );
        if (k == 4 && use_mid_xattn) {
            warp_xattn_bwd(
                F.u.m.stage_x_4_to_7[0], F.u.m.d_x, mu_slots_xattn,
                w_q_h, w_k_h, w_v_h, gamma_attn_h,
                F.d_mu_slots, d_wq_bh, d_wk_bh, d_wv_bh, F.d_gamma_attn_loc, x_scr, lane
            );
        }
    }

    // Recompute Torus stages k = 0, 1, 2 into stage_x_4_to_7[1..3]
    F.u.m.scr_x[0][lane] = F.u.m.stage_x0[lane];
    for (int c = 1; c <= 8; ++c) F.u.m.scr_x[c][lane] = 0.0f;
    __syncwarp(0xffffffffu);
    for (int k = 0; k < 3; ++k) {
        monoid_stage_fwd_one(
            k, F.u.m.scr_x, m_vec, lam_cur_diag,
            al_p, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
            torus_h, root_z_h, root_w_h, eta_crys_h,
            use_u1_sinks, use_bilinear, use_cayley_schur, use_josephson_snap, lane
        );
        for (int c = 0; c < 9; ++c) F.u.m.stage_x_4_to_7[1 + k][c][lane] = F.u.m.scr_x[c][lane];
        __syncwarp(0xffffffffu);
    }

    F.u.m.stage_x_4_to_7[0][0][lane] = F.u.m.stage_x0[lane];
    for (int c = 1; c <= 8; ++c) F.u.m.stage_x_4_to_7[0][c][lane] = 0.0f;
    __syncwarp(0xffffffffu);

    for (int k = 3; k >= 0; --k) {
        const float (*xin)[32] = F.u.m.stage_x_4_to_7[k];
        monoid_stage_bwd_one(
            k, xin, F.u.m.d_x, F.u.m.scr_x, m_vec, lam_cur_diag,
            al_p, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
            torus_h, root_z_h, root_w_h, eta_crys_h,
            use_u1_sinks, use_bilinear, use_cayley_schur, use_josephson_snap,
            d_m_out, dal_p, del_p, dpa_p, dccb_p, dpcb_p, dphi_p, dpsi_p, d_beta_acc,
            d_torus_bh, d_B_schur_bh, F.d_eta_crys_loc, d_lam_diag_out, lane
        );
    }
    d_v0_seq[bt_idx * 32 + lane] += F.u.m.d_x[0][lane];
    if (has_beta && lane == 0) d_beta[bt_idx] += d_beta_acc;
}

extern "C" __global__ void cabinet_bwd_kernel(
    int B, int H_cab, int T, int ckpt_stride, int num_chunks, int n_iters,
    int use_u1_sinks, int use_mid_xattn, int use_vec_riccati, int use_congruent_decay,
    int use_cayley_schur, int use_josephson_snap, int use_bilinear, int control_mode,
    int has_beta, int has_init_state,
    float gamma_prior, float lambda_eq, float damping,
    const float* __restrict__ v_seq,
    const float* __restrict__ v0_seq,
    const float* __restrict__ alpha,
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    const float* __restrict__ beta,
    const float* __restrict__ route_st,
    const unsigned char* __restrict__ valid_blk,
    const float* __restrict__ torus_theta,
    const float* __restrict__ root_z,
    const float* __restrict__ root_w,
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    const float* __restrict__ gamma_attn_arr,
    const float* __restrict__ theta_q,
    const float* __restrict__ eta_crys,
    const StateCkpt* __restrict__ ckpt_buf,
    const int* __restrict__ last_valid_t_global_arr,
    const float* __restrict__ d_v_hat_seq,
    const float* __restrict__ d_v_last_out,
    const float* __restrict__ d_jac_last_out,
    const float* __restrict__ d_lam_last_out,
    const float* __restrict__ d_mu_slots_T,
    const float* __restrict__ d_lam_slots_T,
    const float* __restrict__ d_g_bar_T,
    const float* __restrict__ d_v_prev_T,
    const float* __restrict__ d_jac_prev_T,
    const float* __restrict__ d_d_prev_st_T,
    float* __restrict__ d_v_seq,
    float* __restrict__ d_v0_seq,
    float* __restrict__ d_alpha,
    float* __restrict__ d_erase_logit,
    float* __restrict__ d_p_anc,
    float* __restrict__ d_c_cb,
    float* __restrict__ d_p_cb,
    float* __restrict__ d_phi,
    float* __restrict__ d_psi,
    float* __restrict__ d_beta,
    float* __restrict__ d_route_st,
    float* __restrict__ d_torus_per_bh,
    float* __restrict__ d_B_schur_per_bh,
    float* __restrict__ d_wq_per_bh,
    float* __restrict__ d_wk_per_bh,
    float* __restrict__ d_wv_per_bh,
    float* __restrict__ d_gamma_per_bh,
    float* __restrict__ d_theta_q_per_bh,
    float* __restrict__ d_eta_per_bh,
    float* __restrict__ d_mu_slots_0,
    float* __restrict__ d_lam_slots_0,
    float* __restrict__ d_g_bar_0,
    float* __restrict__ d_v_prev_0,
    float* __restrict__ d_jac_prev_0,
    float* __restrict__ d_d_prev_st_0,
    float* __restrict__ d_lam_last_0
) {
    int bh = blockIdx.x;
    if (bh >= B * H_cab) return;
    int b = bh / H_cab;
    int h = bh - b * H_cab;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    const float* torus_h = torus_theta + h * 64;
    const float* root_z_h = root_z + h * 4096;
    const float* root_w_h = root_w + h * 64;
    const float* w_q_h = w_q + h * 512;
    const float* w_k_h = w_k + h * 128;
    const float* w_v_h = w_v + h * 256;
    float gamma_attn_h = gamma_attn_arr[h];
    const float* theta_q_h = theta_q + h * 8;
    const float* eta_crys_h = eta_crys + h * 4;

    float* d_torus_bh = d_torus_per_bh + bh * 64;
    float* d_B_schur_bh = d_B_schur_per_bh + bh * 4096;
    float* d_wq_bh = d_wq_per_bh + bh * 512;
    float* d_wk_bh = d_wk_per_bh + bh * 128;
    float* d_wv_bh = d_wv_per_bh + bh * 256;

    extern __shared__ unsigned char smem_raw[];
    BwdFixed& F = *reinterpret_cast<BwdFixed*>(smem_raw);
    int n_sub = (ckpt_stride + 3) / 4;
    int n_sub_rem = (n_sub > 1) ? (n_sub - 1) : 0;
    size_t off = sizeof(BwdFixed);

    // Sub-checkpoint & local_snaps compact stride (2624 / 2880 and 1408 / 1664)
    size_t sub_stride_b = control_mode ? 2880 : 2624;
    unsigned char* sub_ckpt_raw = smem_raw + off;
    off += (size_t)n_sub_rem * sub_stride_b;

    size_t snap_stride_b = control_mode ? 1664 : 1408;
    unsigned char* local_snaps_raw = smem_raw + off;
    off += (size_t)4 * snap_stride_b;

    StepTapeLight* local_tape = reinterpret_cast<StepTapeLight*>(smem_raw + off);
    off += (size_t)4 * sizeof(StepTapeLight);

    int need_lam_p_buf = (!control_mode && !use_congruent_decay && use_vec_riccati) ? 1 : 0;
    float* lam_p_buf = need_lam_p_buf ? reinterpret_cast<float*>(smem_raw + off) : nullptr;
    if (need_lam_p_buf) off += (size_t)4 * 36 * sizeof(float);

    float* d_g_bar = control_mode ? reinterpret_cast<float*>(smem_raw + off) : nullptr;
    float* g_hat_tmp = control_mode ? reinterpret_cast<float*>(smem_raw + off + 256) : nullptr;
    float* g_bar_prev_tmp = control_mode ? reinterpret_cast<float*>(smem_raw + off + 288) : nullptr;
    if (control_mode) off += 320;

    float* mu_gn_hist = (n_iters > 1) ? reinterpret_cast<float*>(smem_raw + off) : nullptr;

    for (int idx = tid; idx < 4 * 1024; idx += 128) d_B_schur_bh[idx] = 0.0f;
    for (int idx = tid; idx < 16 * 32; idx += 128) d_wq_bh[idx] = 0.0f;
    for (int idx = tid; idx < 16 * 8; idx += 128) d_wk_bh[idx] = 0.0f;
    for (int idx = tid; idx < 32 * 8; idx += 128) d_wv_bh[idx] = 0.0f;
    if (tid < 64) d_torus_bh[tid] = 0.0f;
    if (tid < 8) F.d_theta_q_loc[tid] = 0.0f;
    if (tid < 4) {
        F.d_eta_crys_loc[tid] = 0.0f;
        F.d_lam_cur_diag[tid] = 0.0f;
        F.d_lam_last_diag[tid] = 0.0f;
    }
    if (tid == 0) F.d_gamma_attn_loc = 0.0f;

    for (int idx = tid; idx < T * 32; idx += 128) {
        d_v_seq[bh * T * 32 + idx] = 0.0f;
        d_v0_seq[bh * T * 32 + idx] = 0.0f;
    }
    for (int idx = tid; idx < T * 8; idx += 128) {
        d_alpha[bh * T * 8 + idx] = 0.0f;
        d_erase_logit[bh * T * 8 + idx] = 0.0f;
        d_route_st[bh * T * 8 + idx] = 0.0f;
        if (use_u1_sinks) d_c_cb[bh * T * 8 + idx] = 0.0f;
    }
    for (int idx = tid; idx < T * 256; idx += 128) {
        d_p_anc[bh * T * 256 + idx] = 0.0f;
        if (use_u1_sinks) d_p_cb[bh * T * 256 + idx] = 0.0f;
    }
    if (use_bilinear) {
        for (int idx = tid; idx < T * 64; idx += 128) {
            d_phi[bh * T * 64 + idx] = 0.0f;
            d_psi[bh * T * 64 + idx] = 0.0f;
        }
    }
    if (has_beta) {
        for (int idx = tid; idx < T; idx += 128) d_beta[bh * T + idx] = 0.0f;
    }

    if (tid < 64) {
        F.d_mu_slots[tid >> 3][tid & 7] = d_mu_slots_T[bh * 64 + tid];
        if (control_mode) d_g_bar[tid] = d_g_bar_T[bh * 64 + tid];
    }
    for (int idx = tid; idx < 8 * 36; idx += 128) {
        int d = idx / 36, s = idx % 36, r, c;
        sym_rc(s, r, c);
        int base = bh * 512 + d * 64;
        float g_rc = d_lam_slots_T[base + r * 8 + c];
        float g_cr = d_lam_slots_T[base + c * 8 + r];
        F.d_lam_slots[d][s] = (r == c) ? g_rc : (g_rc + g_cr);
    }
    if (tid < 32) F.d_v_prev[tid] = d_v_last_out[bh * 32 + tid] + d_v_prev_T[bh * 32 + tid];
    for (int idx = tid; idx < 256; idx += 128) {
        F.d_jac_prev[idx >> 3][idx & 7] = d_jac_last_out[bh * 256 + idx] + d_jac_prev_T[bh * 256 + idx];
    }
    if (tid < 8) F.d_d_prev_st[tid] = d_d_prev_st_T[bh * 8 + tid];

    int last_valid_t_global = last_valid_t_global_arr[bh];
    __syncthreads();

    for (int ch = num_chunks - 1; ch >= 0; --ch) {
        int t_start = ch * ckpt_stride;
        int n_steps = T - t_start;
        if (n_steps > ckpt_stride) n_steps = ckpt_stride;

        // 1. Forward replay across chunk `ch` to populate sub_ckpt[1..n_sub-1] (sub_ckpt[0] == ckpt_buf[ch])
        load_ckpt(&ckpt_buf[bh * num_chunks + ch], F.u.r.rep, tid);
        __syncthreads();

        for (int s = 0; s < n_steps; ++s) {
            int t = t_start + s;
            int bt_idx = bh * T + t;
            if ((s & 3) == 0 && s > 0) {
                int sb_m1 = (s >> 2) - 1;
                unsigned char* dst_p = sub_ckpt_raw + (size_t)sb_m1 * sub_stride_b;
                float* d_mu = reinterpret_cast<float*>(dst_p);
                float* d_lam = d_mu + 64;
                float* d_rest = d_lam + 8 * 36;
                if (control_mode) {
                    if (tid < 64) d_rest[tid] = F.u.r.rep.g_bar[tid >> 3][tid & 7];
                    d_rest += 64;
                }
                if (tid < 64) d_mu[tid] = F.u.r.rep.mu_slots[tid >> 3][tid & 7];
                for (int idx = tid; idx < 8 * 36; idx += 128) d_lam[idx] = F.u.r.rep.lam_slots[idx / 36][idx % 36];
                if (tid < 32) d_rest[tid] = F.u.r.rep.v_prev[tid];
                for (int idx = tid; idx < 256; idx += 128) d_rest[32 + idx] = F.u.r.rep.jac_prev[idx >> 3][idx & 7];
                if (tid < 8) d_rest[288 + tid] = F.u.r.rep.d_prev_st[tid];
                if (tid < 4) d_rest[296 + tid] = F.u.r.rep.lam_last[sym_idx(tid, tid)];
                if (tid == 0) {
                    int* di = reinterpret_cast<int*>(d_rest + 300);
                    di[0] = F.u.r.rep.started;
                    di[1] = F.u.r.rep.last_valid_t;
                }
            }
            __syncthreads();

            int val = (valid_blk[b * T + t] != 0) ? 1 : 0;
            if (!val) continue;

            if (F.u.r.rep.started) {
                if (tid < 4) F.d_lam_cur_diag[tid] = F.u.r.rep.lam_last[sym_idx(tid, tid)];
                __syncthreads();
                eval_phase1_gn(
                    bh, t, T, n_iters,
                    use_u1_sinks, use_mid_xattn, use_vec_riccati, use_congruent_decay,
                    use_cayley_schur, use_josephson_snap, use_bilinear, control_mode,
                    has_beta, gamma_prior, lambda_eq, damping,
                    v_seq, v0_seq, alpha, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta,
                    torus_h, root_z_h, root_w_h, w_q_h, w_k_h, w_v_h, gamma_attn_h, theta_q_h, eta_crys_h,
                    F.u.r.rep.mu_slots, F.u.r.rep.lam_slots, F.u.r.rep.g_bar,
                    F.u.r.rep.v_prev, F.u.r.rep.jac_prev, F.u.r.rep.d_prev_st,
                    F.d_lam_cur_diag, F.u.r.rep.last_valid_t,
                    F.lam_A, F.lam_B, F.lam_C, F.lam_L, F.lam_P, F.lam_D,
                    F.vec_a, F.vec_b, F.vec_c, F.vec_d, g_hat_tmp, g_bar_prev_tmp,
                    F.u.r.stage_x, F.u.r.xattn_pad, &F.u.r.rep.g_bar[0][0], nullptr, tid
                );
                if (tid < 64) {
                    int d = tid >> 3, k = tid & 7;
                    F.u.r.rep.mu_slots[d][k] += F.u.r.rep.d_prev_st[d] * F.vec_c[k];
                }
                for (int idx = tid; idx < 8 * 36; idx += 128) {
                    int d = idx / 36, k = idx % 36, r, c;
                    sym_rc(k, r, c);
                    F.u.r.rep.lam_slots[d][k] += F.u.r.rep.d_prev_st[d] * (F.lam_C[r][c] - F.lam_A[r][c]);
                }
                __syncthreads();
            }

            if (tid < 8) F.r_t[tid] = route_st[bt_idx * 8 + tid];
            __syncthreads();
            if (tid < 8) {
                float mc = 0.0f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) mc = fmaf(F.r_t[d], F.u.r.rep.mu_slots[d][tid], mc);
                F.mu_cur[tid] = mc;
            }
            if (tid < 36) {
                float lc = 0.0f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) lc = fmaf(F.r_t[d], F.u.r.rep.lam_slots[d][tid], lc);
                F.u.r.rep.lam_last[tid] = lc;
            }
            __syncthreads();
            if (tid < 4) F.vec_d[tid] = F.u.r.rep.lam_last[sym_idx(tid, tid)];
            __syncthreads();

            if (warp == 0) {
                F.u.r.stage_x[0][lane] = v0_seq[bt_idx * 32 + lane];
                for (int c = 1; c <= 8; ++c) F.u.r.stage_x[c][lane] = 0.0f;
                __syncwarp(0xffffffffu);
                for (int k = 0; k < 8; ++k) {
                    if (k == 4 && use_mid_xattn) {
                        warp_xattn_fwd(
                            F.u.r.stage_x, F.u.r.rep.mu_slots, w_q_h, w_k_h, w_v_h, gamma_attn_h,
                            F.u.r.xattn_pad, lane
                        );
                    }
                    monoid_stage_fwd_one(
                        k, F.u.r.stage_x, F.mu_cur, F.vec_d,
                        alpha + bt_idx * 8, erase_logit + bt_idx * 8, p_anc + bt_idx * 256,
                        use_u1_sinks ? (c_cb + bt_idx * 8) : nullptr,
                        use_u1_sinks ? (p_cb + bt_idx * 256) : nullptr,
                        use_bilinear ? (phi + bt_idx * 64) : nullptr,
                        use_bilinear ? (psi + bt_idx * 64) : nullptr,
                        has_beta ? beta[bt_idx] : 1.0f,
                        torus_h, root_z_h, root_w_h, eta_crys_h,
                        use_u1_sinks, use_bilinear, use_cayley_schur, use_josephson_snap, lane
                    );
                }
            }
            __syncthreads();

            if (tid < 32) F.u.r.rep.v_prev[tid] = F.u.r.stage_x[0][tid];
            for (int idx = tid; idx < 256; idx += 128) F.u.r.rep.jac_prev[idx >> 3][idx & 7] = F.u.r.stage_x[1 + (idx & 7)][idx >> 3];
            if (tid < 8) F.u.r.rep.d_prev_st[tid] = F.r_t[tid];
            if (tid == 0) { F.u.r.rep.started = 1; F.u.r.rep.last_valid_t = t; }
            __syncthreads();
        }

        // 2. Reverse pass across 4-step sub-blocks
        int max_sb = (n_steps - 1) >> 2;
        for (int sb = max_sb; sb >= 0; --sb) {
            int s0 = sb * 4;
            int s1 = s0 + 4;
            if (s1 > n_steps) s1 = n_steps;

            if (sb == 0) {
                load_ckpt(&ckpt_buf[bh * num_chunks + ch], F.u.r.rep, tid);
            } else {
                const unsigned char* src_p = sub_ckpt_raw + (size_t)(sb - 1) * sub_stride_b;
                const float* s_mu = reinterpret_cast<const float*>(src_p);
                const float* s_lam = s_mu + 64;
                const float* s_rest = s_lam + 8 * 36;
                if (control_mode) {
                    if (tid < 64) F.u.r.rep.g_bar[tid >> 3][tid & 7] = s_rest[tid];
                    s_rest += 64;
                }
                if (tid < 64) F.u.r.rep.mu_slots[tid >> 3][tid & 7] = s_mu[tid];
                for (int idx = tid; idx < 8 * 36; idx += 128) F.u.r.rep.lam_slots[idx / 36][idx % 36] = s_lam[idx];
                if (tid < 32) F.u.r.rep.v_prev[tid] = s_rest[tid];
                for (int idx = tid; idx < 256; idx += 128) F.u.r.rep.jac_prev[idx >> 3][idx & 7] = s_rest[32 + idx];
                if (tid < 8) F.u.r.rep.d_prev_st[tid] = s_rest[288 + tid];
                if (tid < 4) F.u.r.rep.lam_last[sym_idx(tid, tid)] = s_rest[296 + tid];
                if (tid == 0) {
                    const int* si = reinterpret_cast<const int*>(s_rest + 300);
                    F.u.r.rep.started = si[0];
                    F.u.r.rep.last_valid_t = si[1];
                }
            }
            __syncthreads();

            // Forward replay ONLY `s1 - s0 <= 4` steps to populate local_snaps[0..3] & local_tape[0..3]
            for (int ss = s0; ss < s1; ++ss) {
                int ls = ss - s0;
                int t = t_start + ss;
                int bt_idx = bh * T + t;

                float* snap_mu = reinterpret_cast<float*>(local_snaps_raw + (size_t)ls * snap_stride_b);
                float* snap_lam = snap_mu + 64;
                float* snap_gb = snap_lam + 8 * 36;
                if (tid < 64) {
                    snap_mu[tid] = F.u.r.rep.mu_slots[tid >> 3][tid & 7];
                    if (control_mode) snap_gb[tid] = F.u.r.rep.g_bar[tid >> 3][tid & 7];
                }
                for (int idx = tid; idx < 8 * 36; idx += 128) {
                    snap_lam[idx] = F.u.r.rep.lam_slots[idx / 36][idx % 36];
                }

                if (tid < 32) local_tape[ls].v_prev_in[tid] = F.u.r.rep.v_prev[tid];
                for (int idx = tid; idx < 256; idx += 128) {
                    local_tape[ls].jac_prev_in[idx >> 3][idx & 7] = F.u.r.rep.jac_prev[idx >> 3][idx & 7];
                }
                if (tid < 8) local_tape[ls].d_prev_st_in[tid] = F.u.r.rep.d_prev_st[tid];
                if (tid < 4) local_tape[ls].lam_last_diag[tid] = F.u.r.rep.lam_last[sym_idx(tid, tid)];
                int val = (valid_blk[b * T + t] != 0) ? 1 : 0;
                int cont = (val && F.u.r.rep.started) ? 1 : 0;
                if (tid == 0) {
                    local_tape[ls].started_in = F.u.r.rep.started;
                    local_tape[ls].cont = cont;
                    local_tape[ls].valid = val;
                    local_tape[ls].last_valid_t_in = F.u.r.rep.last_valid_t;
                }
                __syncthreads();
                if (!val) continue;

                if (cont) {
                    eval_phase1_gn(
                        bh, t, T, n_iters,
                        use_u1_sinks, use_mid_xattn, use_vec_riccati, use_congruent_decay,
                        use_cayley_schur, use_josephson_snap, use_bilinear, control_mode,
                        has_beta, gamma_prior, lambda_eq, damping,
                        v_seq, v0_seq, alpha, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta,
                        torus_h, root_z_h, root_w_h, w_q_h, w_k_h, w_v_h, gamma_attn_h, theta_q_h, eta_crys_h,
                        F.u.r.rep.mu_slots, F.u.r.rep.lam_slots, F.u.r.rep.g_bar,
                        F.u.r.rep.v_prev, F.u.r.rep.jac_prev, F.u.r.rep.d_prev_st,
                        local_tape[ls].lam_last_diag, F.u.r.rep.last_valid_t,
                        F.lam_A, F.lam_B, F.lam_C, F.lam_L, F.lam_P, F.lam_D,
                        F.vec_a, F.vec_b, F.vec_c, F.vec_d, g_hat_tmp, g_bar_prev_tmp,
                        F.u.r.stage_x, F.u.r.xattn_pad, &F.u.r.rep.g_bar[0][0],
                        (mu_gn_hist != nullptr) ? (mu_gn_hist + ls * 32) : nullptr, tid
                    );
                    if (tid < 8) local_tape[ls].delta[tid] = F.vec_c[tid];
                    if (tid < 36) {
                        int r, c; sym_rc(tid, r, c);
                        local_tape[ls].lam_upd[tid] = F.lam_C[r][c];
                        if (lam_p_buf != nullptr) lam_p_buf[ls * 36 + tid] = F.lam_B[r][c];
                    }
                    if (ss < s1 - 1) {
                        if (tid < 64) {
                            int d = tid >> 3, k = tid & 7;
                            F.u.r.rep.mu_slots[d][k] += F.u.r.rep.d_prev_st[d] * F.vec_c[k];
                        }
                        for (int idx = tid; idx < 8 * 36; idx += 128) {
                            int d = idx / 36, k = idx % 36, r, c;
                            sym_rc(k, r, c);
                            F.u.r.rep.lam_slots[d][k] += F.u.r.rep.d_prev_st[d] * (F.lam_C[r][c] - F.lam_A[r][c]);
                        }
                    }
                    __syncthreads();
                }

                if (ss < s1 - 1) {
                    if (tid < 8) F.r_t[tid] = route_st[bt_idx * 8 + tid];
                    __syncthreads();
                    if (tid < 8) {
                        float mc = 0.0f;
                        #pragma unroll
                        for (int d = 0; d < 8; ++d) mc = fmaf(F.r_t[d], F.u.r.rep.mu_slots[d][tid], mc);
                        F.mu_cur[tid] = mc;
                    }
                    if (tid < 36) {
                        float lc = 0.0f;
                        #pragma unroll
                        for (int d = 0; d < 8; ++d) lc = fmaf(F.r_t[d], F.u.r.rep.lam_slots[d][tid], lc);
                        F.u.r.rep.lam_last[tid] = lc;
                    }
                    __syncthreads();
                    if (tid < 4) F.vec_d[tid] = F.u.r.rep.lam_last[sym_idx(tid, tid)];
                    __syncthreads();

                    if (warp == 0) {
                        F.u.r.stage_x[0][lane] = v0_seq[bt_idx * 32 + lane];
                        for (int c = 1; c <= 8; ++c) F.u.r.stage_x[c][lane] = 0.0f;
                        __syncwarp(0xffffffffu);
                        for (int k = 0; k < 8; ++k) {
                            if (k == 4 && use_mid_xattn) {
                                warp_xattn_fwd(
                                    F.u.r.stage_x, F.u.r.rep.mu_slots, w_q_h, w_k_h, w_v_h, gamma_attn_h,
                                    F.u.r.xattn_pad, lane
                                );
                            }
                            monoid_stage_fwd_one(
                                k, F.u.r.stage_x, F.mu_cur, F.vec_d,
                                alpha + bt_idx * 8, erase_logit + bt_idx * 8, p_anc + bt_idx * 256,
                                use_u1_sinks ? (c_cb + bt_idx * 8) : nullptr,
                                use_u1_sinks ? (p_cb + bt_idx * 256) : nullptr,
                                use_bilinear ? (phi + bt_idx * 64) : nullptr,
                                use_bilinear ? (psi + bt_idx * 64) : nullptr,
                                has_beta ? beta[bt_idx] : 1.0f,
                                torus_h, root_z_h, root_w_h, eta_crys_h,
                                use_u1_sinks, use_bilinear, use_cayley_schur, use_josephson_snap, lane
                            );
                        }
                    }
                    __syncthreads();
                    if (tid < 32) F.u.r.rep.v_prev[tid] = F.u.r.stage_x[0][tid];
                    for (int idx = tid; idx < 256; idx += 128) F.u.r.rep.jac_prev[idx >> 3][idx & 7] = F.u.r.stage_x[1 + (idx & 7)][idx >> 3];
                    if (tid < 8) F.u.r.rep.d_prev_st[tid] = F.r_t[tid];
                    if (tid == 0) { F.u.r.rep.started = 1; F.u.r.rep.last_valid_t = t; }
                    __syncthreads();
                }
            }

            // Reverse loop over s = s1 - 1 down to s0
            for (int s = s1 - 1; s >= s0; --s) {
                int ls = s - s0;
                int t = t_start + s;
                int bt_idx = bh * T + t;
                if (!local_tape[ls].valid) {
                    if (tid < 32) d_v_seq[bt_idx * 32 + tid] += d_v_hat_seq[bt_idx * 32 + tid];
                    __syncthreads();
                    continue;
                }

                const float* snap_mu = reinterpret_cast<const float*>(local_snaps_raw + (size_t)ls * snap_stride_b);
                const float* snap_lam = snap_mu + 64;
                const float* snap_gb = snap_lam + 8 * 36;

                if (tid < 64) {
                    int d = tid >> 3, k = tid & 7;
                    float add = local_tape[ls].cont ? (local_tape[ls].d_prev_st_in[d] * local_tape[ls].delta[k]) : 0.0f;
                    F.mu_post[d][k] = snap_mu[tid] + add;
                }
                if (tid < 8) {
                    F.r_t[tid] = route_st[bt_idx * 8 + tid];
                    F.d_r_t[tid] = F.d_d_prev_st[tid];
                    F.d_d_prev_st[tid] = 0.0f;
                }
                __syncthreads();

                if (tid < 8) {
                    float mc = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) mc = fmaf(F.r_t[d], F.mu_post[d][tid], mc);
                    F.mu_cur[tid] = mc;
                    F.d_mu_cur[tid] = 0.0f;
                }
                if (tid < 4) {
                    int k = tid;
                    int si = sym_idx(k, k);
                    float lc = 0.0f;
                    float lpr = 0.0f;
                    if (local_tape[ls].cont) {
                        #pragma unroll
                        for (int d = 0; d < 8; ++d) lpr = fmaf(local_tape[ls].d_prev_st_in[d], snap_lam[d * 36 + si], lpr);
                    }
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        float lp = snap_lam[d * 36 + si];
                        if (local_tape[ls].cont) lp += local_tape[ls].d_prev_st_in[d] * (local_tape[ls].lam_upd[si] - lpr);
                        lc = fmaf(F.r_t[d], lp, lc);
                    }
                    F.vec_d[k] = lc; // lam_cur_diag[k]
                    F.d_lam_cur_diag[k] = F.d_lam_last_diag[k];
                    F.d_lam_last_diag[k] = 0.0f;
                }
                __syncthreads();

                // If t == last_valid_t_global, route d_lam_last -> lam_slots_post
                if (t == last_valid_t_global) {
                    if (tid < 64) {
                        int r = tid >> 3, c = tid & 7;
                        F.lam_A[r][c] = 0.5f * (d_lam_last_out[bh * 64 + r * 8 + c] + d_lam_last_out[bh * 64 + c * 8 + r]);
                    }
                    __syncthreads();
                    if (tid < 8) {
                        int d = tid;
                        float dot = 0.0f;
                        for (int r = 0; r < 8; ++r) {
                            for (int c = 0; c < 8; ++c) {
                                int si = sym_idx(r, c);
                                float lp = snap_lam[d * 36 + si];
                                if (local_tape[ls].cont) {
                                    float lpr = 0.0f;
                                    #pragma unroll
                                    for (int d2 = 0; d2 < 8; ++d2) lpr = fmaf(local_tape[ls].d_prev_st_in[d2], snap_lam[d2 * 36 + si], lpr);
                                    lp += local_tape[ls].d_prev_st_in[d] * (local_tape[ls].lam_upd[si] - lpr);
                                }
                                dot = fmaf(F.lam_A[r][c], lp, dot);
                            }
                        }
                        F.d_r_t[d] += dot;
                    }
                    for (int idx = tid; idx < 8 * 36; idx += 128) {
                        int d = idx / 36, s_i = idx % 36, r, c;
                        sym_rc(s_i, r, c);
                        float mult = (r == c) ? 1.0f : 2.0f;
                        F.d_lam_slots[d][s_i] += F.r_t[d] * mult * F.lam_A[r][c];
                    }
                }
                __syncthreads();

                // Incoming d_v_hat_t & d_jac_t into F.u.m.d_x
                if (tid < 32) {
                    F.u.m.d_x[0][tid] = d_v_hat_seq[bt_idx * 32 + tid] + F.d_v_prev[tid];
                    F.d_v_prev[tid] = 0.0f;
                }
                for (int idx = tid; idx < 256; idx += 128) {
                    int d = idx >> 3, c = idx & 7;
                    F.u.m.d_x[1 + c][d] = F.d_jac_prev[d][c];
                    F.d_jac_prev[d][c] = 0.0f;
                }
                if (tid == 0) F.d_beta_tmp = 0.0f;
                __syncthreads();

                // Phase 3: Monoid + XAttn backward
                if (warp == 0) {
                    monoid_bwd_phase3(
                        bh, bt_idx, F.mu_cur, F.mu_post, F.vec_d,
                        use_u1_sinks, use_mid_xattn, use_bilinear,
                        use_cayley_schur, use_josephson_snap, has_beta,
                        v0_seq, alpha, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta,
                        torus_h, root_z_h, root_w_h, w_q_h, w_k_h, w_v_h, gamma_attn_h, eta_crys_h,
                        F, d_v0_seq, d_alpha, d_erase_logit, d_p_anc, d_c_cb, d_p_cb, d_phi, d_psi, d_beta,
                        d_torus_bh, d_B_schur_bh, d_wq_bh, d_wk_bh, d_wv_bh,
                        F.d_mu_cur, F.d_lam_cur_diag, F.d_beta_tmp, lane
                    );
                }
                __syncthreads();

                // Backprop d_lam_cur_diag -> d_route_st & F.d_lam_slots (if Josephson snap)
                if (use_josephson_snap) {
                    if (tid < 8) {
                        int d = tid;
                        float add_d = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            int si = sym_idx(k, k);
                            float lp = snap_lam[d * 36 + si];
                            if (local_tape[ls].cont) {
                                float lpr = 0.0f;
                                #pragma unroll
                                for (int d2 = 0; d2 < 8; ++d2) lpr = fmaf(local_tape[ls].d_prev_st_in[d2], snap_lam[d2 * 36 + si], lpr);
                                lp += local_tape[ls].d_prev_st_in[d] * (local_tape[ls].lam_upd[si] - lpr);
                            }
                            add_d = fmaf(F.d_lam_cur_diag[k], lp, add_d);
                        }
                        F.d_r_t[d] += add_d;
                    }
                    if (tid < 32) {
                        int d = tid >> 2, k = tid & 3;
                        F.d_lam_slots[d][sym_idx(k, k)] += F.r_t[d] * F.d_lam_cur_diag[k];
                    }
                }
                __syncthreads();

                // Phase 2 backward: mu_cur = sum_d r_t[d] * mu_post[d]
                if (tid < 8) {
                    int d = tid;
                    float dot = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) dot = fmaf(F.d_mu_cur[k], F.mu_post[d][k], dot);
                    d_route_st[bt_idx * 8 + d] = F.d_r_t[d] + dot;
                }
                if (tid < 64) {
                    int d = tid >> 3, k = tid & 7;
                    F.d_mu_slots[d][k] += F.r_t[d] * F.d_mu_cur[k];
                }
                __syncthreads();

                if (!local_tape[ls].cont) continue;

                float beta_t = has_beta ? beta[bt_idx] : 1.0f;
                if (tid == 0) F.d_beta_tmp = 0.0f;

                // 1a. Unroll slots update
                if (tid < 8) {
                    float dd = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) dd = fmaf(local_tape[ls].d_prev_st_in[d], F.d_mu_slots[d][tid], dd);
                    F.vec_a[tid] = dd; // d_delta_tot
                }
                if (tid < 64) {
                    int r = tid >> 3, c = tid & 7;
                    int si = sym_idx(r, c);
                    float mult = (r == c) ? 1.0f : 0.5f;
                    float dl = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) dl = fmaf(local_tape[ls].d_prev_st_in[d], mult * F.d_lam_slots[d][si], dl);
                    F.lam_A[r][c] = dl; // d_lam_upd_raw
                }
                __syncthreads();
                if (tid < 64) {
                    int r = tid >> 3, c = tid & 7;
                    float sym = 0.5f * (F.lam_A[r][c] + F.lam_A[c][r]);
                    F.lam_B[r][c] = sym; // d_lam_upd (sym)
                    F.lam_C[r][c] = -sym; // d_lam_p_raw_from_slots
                }
                if (tid < 8) {
                    int d = tid;
                    float add_d = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) add_d = fmaf(F.d_mu_slots[d][k], local_tape[ls].delta[k], add_d);
                    for (int si = 0; si < 36; ++si) {
                        float lpr = 0.0f;
                        #pragma unroll
                        for (int d2 = 0; d2 < 8; ++d2) lpr = fmaf(local_tape[ls].d_prev_st_in[d2], snap_lam[d2 * 36 + si], lpr);
                        add_d = fmaf(F.d_lam_slots[d][si], local_tape[ls].lam_upd[si] - lpr, add_d);
                    }
                    F.d_d_prev_st[d] += add_d;
                }
                __syncthreads();
                for (int idx = tid; idx < 8 * 36; idx += 128) {
                    int d = idx / 36, si = idx % 36, r, c;
                    sym_rc(si, r, c);
                    float mult = (r == c) ? 1.0f : 2.0f;
                    F.d_lam_slots[d][si] += local_tape[ls].d_prev_st_in[d] * mult * F.lam_C[r][c];
                }
                __syncthreads();

                // Recompute lam_p_raw -> F.lam_A, and lam_p -> F.lam_P (when congruent/control/raw) or load from lam_p_buf
                if (tid < 36) {
                    int r, c; sym_rc(tid, r, c);
                    float lpr = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) lpr = fmaf(local_tape[ls].d_prev_st_in[d], snap_lam[d * 36 + tid], lpr);
                    F.lam_A[r][c] = lpr;
                    F.lam_A[c][r] = lpr;
                }
                __syncthreads();

                int eff_iters = (local_tape[ls].last_valid_t_in >= 0) ? n_iters : 1;
                if (eff_iters == 1) {
                    if (tid < 64) {
                        int r = tid >> 3, c = tid & 7;
                        float lu = local_tape[ls].lam_upd[sym_idx(r, c)];
                        F.lam_P[r][c] = lu + ((r == c) ? damping : 0.0f);
                    }
                    __syncthreads();
                    if (warp == 0) {
                        warp_chol8(F.lam_P, F.lam_L, lane);
                        warp_chol8_solve_vec(F.lam_L, F.vec_a, F.vec_b, lane); // vec_b = d_jtr
                    }
                    __syncthreads();
                    if (tid < 64) {
                        int r = tid >> 3, c = tid & 7;
                        float dH = -0.5f * (F.vec_b[r] * local_tape[ls].delta[c] + local_tape[ls].delta[r] * F.vec_b[c]);
                        F.lam_D[r][c] = F.lam_B[r][c] + dH;
                    }
                    __syncthreads();

                    if (warp == 0) {
                        float db_l = 0.0f;
                        if (lane < 8) {
                            float s_jtr = 0.0f;
                            for (int d = 0; d < 32; ++d) s_jtr = fmaf(local_tape[ls].jac_prev_in[d][lane], v_seq[bt_idx * 32 + d] - local_tape[ls].v_prev_in[d], s_jtr);
                            db_l += F.vec_b[lane] * s_jtr;
                        }
                        float db_jtj = 0.0f;
                        for (int r = 0; r < 8; ++r) {
                            for (int c = 0; c < 8; ++c) {
                                float jp = local_tape[ls].jac_prev_in[lane][r] * local_tape[ls].jac_prev_in[lane][c];
                                db_jtj = fmaf(F.lam_D[r][c], jp, db_jtj);
                            }
                        }
                        float db_s = warp_sum32(((lane < 8) ? db_l : 0.0f) + db_jtj);
                        if (lane == 0) F.d_beta_tmp += db_s;
                    }
                    if (tid < 32) {
                        float derr = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) derr = fmaf(local_tape[ls].jac_prev_in[tid][k], F.vec_b[k], derr);
                        derr *= beta_t;
                        d_v_seq[bt_idx * 32 + tid] += derr;
                        F.d_v_prev[tid] -= derr;
                    }
                    for (int idx = tid; idx < 256; idx += 128) {
                        int d = idx >> 3, k = idx & 7;
                        float err_d = v_seq[bt_idx * 32 + d] - local_tape[ls].v_prev_in[d];
                        float dj = beta_t * err_d * F.vec_b[k];
                        float acc = 0.0f;
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) acc = fmaf(local_tape[ls].jac_prev_in[d][l], F.lam_D[l][k], acc);
                        F.d_jac_prev[d][k] += dj + 2.0f * beta_t * acc;
                    }
                    __syncthreads();
                } else {
                    // n_iters == 3 backward
                    // First compute lam_p in F.lam_P (from lam_p_buf or congruent decay)
                    if (lam_p_buf != nullptr) {
                        if (tid < 64) {
                            int r = tid >> 3, c = tid & 7;
                            F.lam_P[r][c] = lam_p_buf[ls * 36 + sym_idx(r, c)];
                        }
                    } else if (use_congruent_decay && !control_mode) {
                        if (warp == 0) warp_congruent_fwd(F.lam_A, theta_q_h, lambda_eq, F.lam_P, lane);
                    } else {
                        if (tid < 64) {
                            int r = tid >> 3, c = tid & 7;
                            F.lam_P[r][c] = F.lam_A[r][c];
                        }
                    }
                    if (tid < 8) F.vec_b[tid] = -F.vec_a[tid];
                    if (tid < 64) {
                        int r = tid >> 3, c = tid & 7;
                        F.lam_D[r][c] = F.lam_B[r][c];
                    }
                    __syncthreads();

                    int bp_idx = bh * T + local_tape[ls].last_valid_t_in;
                    // Recompute final monoid at mu_gn[eff_iters]
                    if (warp == 0) {
                        F.u.m.scr_x[0][lane] = v0_seq[bp_idx * 32 + lane];
                        for (int c = 1; c <= 8; ++c) F.u.m.scr_x[c][lane] = 0.0f;
                        __syncwarp(0xffffffffu);
                        for (int k = 0; k < 8; ++k) {
                            if (k == 4 && use_mid_xattn) {
                                float* x_scr = reinterpret_cast<float*>(&F.u.m.stage_x_4_to_7[1][0][0]);
                                warp_xattn_fwd(
                                    F.u.m.scr_x, reinterpret_cast<const float (*)[8]>(snap_mu),
                                    w_q_h, w_k_h, w_v_h, gamma_attn_h, x_scr, lane
                                );
                            }
                            monoid_stage_fwd_one(
                                k, F.u.m.scr_x, mu_gn_hist + (ls * 32 + eff_iters * 8), local_tape[ls].lam_last_diag,
                                alpha + bp_idx * 8, erase_logit + bp_idx * 8, p_anc + bp_idx * 256,
                                use_u1_sinks ? (c_cb + bp_idx * 8) : nullptr,
                                use_u1_sinks ? (p_cb + bp_idx * 256) : nullptr,
                                use_bilinear ? (phi + bp_idx * 64) : nullptr,
                                use_bilinear ? (psi + bp_idx * 64) : nullptr,
                                has_beta ? beta[bp_idx] : 1.0f,
                                torus_h, root_z_h, root_w_h, eta_crys_h,
                                use_u1_sinks, use_bilinear, use_cayley_schur, use_josephson_snap, lane
                            );
                        }
                        float db_jtj = 0.0f;
                        for (int r = 0; r < 8; ++r) {
                            for (int c = 0; c < 8; ++c) {
                                db_jtj = fmaf(F.lam_B[r][c], F.u.m.scr_x[1 + r][lane] * F.u.m.scr_x[1 + c][lane], db_jtj);
                            }
                        }
                        float db_s = warp_sum32(db_jtj);
                        if (lane == 0) F.d_beta_tmp += db_s;

                        F.u.m.d_x[0][lane] = 0.0f;
                        for (int k = 0; k < 8; ++k) {
                            float acc = 0.0f;
                            #pragma unroll
                            for (int l = 0; l < 8; ++l) acc = fmaf(F.u.m.scr_x[1 + l][lane], F.lam_B[l][k], acc);
                            F.u.m.d_x[1 + k][lane] = 2.0f * beta_t * acc;
                        }
                    }
                    __syncthreads();
                    if (tid < 8) F.vec_c[tid] = 0.0f;
                    __syncthreads();
                    if (warp == 0) {
                        float d_bt_p = 0.0f;
                        monoid_bwd_phase3(
                            bh, bp_idx, mu_gn_hist + (ls * 32 + eff_iters * 8),
                            reinterpret_cast<const float (*)[8]>(snap_mu),
                            local_tape[ls].lam_last_diag,
                            use_u1_sinks, use_mid_xattn, use_bilinear,
                            use_cayley_schur, use_josephson_snap, has_beta,
                            v0_seq, alpha, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta,
                            torus_h, root_z_h, root_w_h, w_q_h, w_k_h, w_v_h, gamma_attn_h, eta_crys_h,
                            F, d_v0_seq, d_alpha, d_erase_logit, d_p_anc, d_c_cb, d_p_cb, d_phi, d_psi, d_beta,
                            d_torus_bh, d_B_schur_bh, d_wq_bh, d_wk_bh, d_wv_bh,
                            F.vec_c, F.d_lam_last_diag, d_bt_p, lane
                        );
                    }
                    __syncthreads();
                    if (tid < 8) F.vec_a[tid] += F.vec_c[tid];
                    __syncthreads();

                    // Loop it = eff_iters - 1 down to 0
                    for (int it = eff_iters - 1; it >= 0; --it) {
                        const float* mu_it = mu_gn_hist + (ls * 32 + it * 8);
                        const float* mu_next = mu_gn_hist + (ls * 32 + (it + 1) * 8);
                        if (it == 0) {
                            if (tid < 32) F.u.m.scr_x[0][tid] = local_tape[ls].v_prev_in[tid];
                            for (int idx = tid; idx < 256; idx += 128) F.u.m.scr_x[1 + (idx & 7)][idx >> 3] = local_tape[ls].jac_prev_in[idx >> 3][idx & 7];
                        } else {
                            if (warp == 0) {
                                F.u.m.scr_x[0][lane] = v0_seq[bp_idx * 32 + lane];
                                for (int c = 1; c <= 8; ++c) F.u.m.scr_x[c][lane] = 0.0f;
                                __syncwarp(0xffffffffu);
                                for (int k = 0; k < 8; ++k) {
                                    if (k == 4 && use_mid_xattn) {
                                        float* x_scr = reinterpret_cast<float*>(&F.u.m.stage_x_4_to_7[1][0][0]);
                                        warp_xattn_fwd(
                                            F.u.m.scr_x, reinterpret_cast<const float (*)[8]>(snap_mu),
                                            w_q_h, w_k_h, w_v_h, gamma_attn_h, x_scr, lane
                                        );
                                    }
                                    monoid_stage_fwd_one(
                                        k, F.u.m.scr_x, mu_it, local_tape[ls].lam_last_diag,
                                        alpha + bp_idx * 8, erase_logit + bp_idx * 8, p_anc + bp_idx * 256,
                                        use_u1_sinks ? (c_cb + bp_idx * 8) : nullptr,
                                        use_u1_sinks ? (p_cb + bp_idx * 256) : nullptr,
                                        use_bilinear ? (phi + bp_idx * 64) : nullptr,
                                        use_bilinear ? (psi + bp_idx * 64) : nullptr,
                                        has_beta ? beta[bp_idx] : 1.0f,
                                        torus_h, root_z_h, root_w_h, eta_crys_h,
                                        use_u1_sinks, use_bilinear, use_cayley_schur, use_josephson_snap, lane
                                    );
                                }
                            }
                        }
                        __syncthreads();
                        if (tid < 64) {
                            int r = tid >> 3, c = tid & 7;
                            float s_jj = 0.0f;
                            for (int d = 0; d < 32; ++d) s_jj = fmaf(F.u.m.scr_x[1 + r][d], F.u.m.scr_x[1 + c][d], s_jj);
                            F.lam_A[r][c] = F.lam_P[r][c] + beta_t * s_jj + ((r == c) ? damping : 0.0f);
                        }
                        __syncthreads();
                        if (warp == 0) {
                            warp_chol8(F.lam_A, F.lam_L, lane);
                            warp_chol8_solve_vec(F.lam_L, F.vec_a, F.vec_c, lane); // vec_c = d_rhs_it
                        }
                        __syncthreads();

                        if (tid < 8) F.vec_d[tid] = mu_next[tid] - mu_it[tid];
                        __syncthreads();
                        if (tid < 64) {
                            int r = tid >> 3, c = tid & 7;
                            float dH = -0.5f * (F.vec_c[r] * F.vec_d[c] + F.vec_d[r] * F.vec_c[c]);
                            F.lam_A[r][c] = dH;
                            float diff_r = mu_it[r] - mu_gn_hist[ls * 32 + r];
                            float diff_c = mu_it[c] - mu_gn_hist[ls * 32 + c];
                            float d_lp_rhs = -0.5f * (F.vec_c[r] * diff_c + diff_r * F.vec_c[c]);
                            F.lam_D[r][c] += dH + d_lp_rhs;
                        }
                        if (tid < 8) {
                            float lp_dr = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) lp_dr = fmaf(F.lam_P[tid][j], F.vec_c[j], lp_dr);
                            F.vec_a[tid] -= lp_dr;
                            F.vec_b[tid] += lp_dr;
                        }
                        __syncthreads();

                        if (warp == 0) {
                            float db_l = 0.0f;
                            if (lane < 8) {
                                float s_jtr = 0.0f;
                                for (int d = 0; d < 32; ++d) s_jtr = fmaf(F.u.m.scr_x[1 + lane][d], v_seq[bt_idx * 32 + d] - F.u.m.scr_x[0][d], s_jtr);
                                db_l += F.vec_c[lane] * s_jtr;
                            }
                            float db_jtj = 0.0f;
                            for (int r = 0; r < 8; ++r) {
                                for (int c = 0; c < 8; ++c) {
                                    db_jtj = fmaf(F.lam_A[r][c], F.u.m.scr_x[1 + r][lane] * F.u.m.scr_x[1 + c][lane], db_jtj);
                                }
                            }
                            float db_s = warp_sum32(((lane < 8) ? db_l : 0.0f) + db_jtj);
                            if (lane == 0) F.d_beta_tmp += db_s;

                            float derr = 0.0f;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) derr = fmaf(F.u.m.scr_x[1 + k][lane], F.vec_c[k], derr);
                            derr *= beta_t;
                            d_v_seq[bt_idx * 32 + lane] += derr;

                            float err_d = v_seq[bt_idx * 32 + lane] - F.u.m.scr_x[0][lane];
                            F.u.m.d_x[0][lane] = -derr;
                            for (int k = 0; k < 8; ++k) {
                                float acc = 0.0f;
                                #pragma unroll
                                for (int l = 0; l < 8; ++l) acc = fmaf(F.u.m.scr_x[1 + l][lane], F.lam_A[l][k], acc);
                                F.u.m.d_x[1 + k][lane] = beta_t * err_d * F.vec_c[k] + 2.0f * beta_t * acc;
                            }
                        }
                        __syncthreads();

                        if (it == 0) {
                            if (tid < 32) F.d_v_prev[tid] += F.u.m.d_x[0][tid];
                            for (int idx = tid; idx < 256; idx += 128) F.d_jac_prev[idx >> 3][idx & 7] += F.u.m.d_x[1 + (idx & 7)][idx >> 3];
                            __syncthreads();
                        } else {
                            if (tid < 8) F.vec_d[tid] = 0.0f;
                            __syncthreads();
                            if (warp == 0) {
                                float d_bt_p = 0.0f;
                                monoid_bwd_phase3(
                                    bh, bp_idx, mu_it,
                                    reinterpret_cast<const float (*)[8]>(snap_mu),
                                    local_tape[ls].lam_last_diag,
                                    use_u1_sinks, use_mid_xattn, use_bilinear,
                                    use_cayley_schur, use_josephson_snap, has_beta,
                                    v0_seq, alpha, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta,
                                    torus_h, root_z_h, root_w_h, w_q_h, w_k_h, w_v_h, gamma_attn_h, eta_crys_h,
                                    F, d_v0_seq, d_alpha, d_erase_logit, d_p_anc, d_c_cb, d_p_cb, d_phi, d_psi, d_beta,
                                    d_torus_bh, d_B_schur_bh, d_wq_bh, d_wk_bh, d_wv_bh,
                                    F.vec_d, F.d_lam_last_diag, d_bt_p, lane
                                );
                            }
                            __syncthreads();
                            if (tid < 8) F.vec_a[tid] += F.vec_d[tid];
                            __syncthreads();
                        }
                    }

                    if (tid < 8) {
                        int d = tid;
                        float dot = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) dot = fmaf(F.vec_b[k] + F.vec_a[k], snap_mu[d * 8 + k], dot);
                        F.d_d_prev_st[d] += dot;
                    }
                    if (tid < 64) {
                        int d = tid >> 3, k = tid & 7;
                        F.d_mu_slots[d][k] += local_tape[ls].d_prev_st_in[d] * (F.vec_b[k] + F.vec_a[k]);
                    }
                    __syncthreads();
                }

                // 1c. Backprop d_lam_p (F.lam_D) through control_mode / congruent / Riccati / raw
                if (tid < 36) {
                    int r, c; sym_rc(tid, r, c);
                    float lpr = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) lpr = fmaf(local_tape[ls].d_prev_st_in[d], snap_lam[d * 36 + tid], lpr);
                    F.lam_A[r][c] = lpr;
                    F.lam_A[c][r] = lpr;
                }
                __syncthreads();

                if (control_mode) {
                    if (warp == 0) {
                        if (lane < 8) {
                            float rg = 0.0f;
                            for (int d = 0; d < 32; ++d) rg = fmaf(local_tape[ls].jac_prev_in[d][lane], v_seq[bt_idx * 32 + d] - local_tape[ls].v_prev_in[d], rg);
                            F.vec_a[lane] = rg;
                            float gbp = 0.0f;
                            #pragma unroll
                            for (int sl = 0; sl < 8; ++sl) gbp = fmaf(local_tape[ls].d_prev_st_in[sl], snap_gb[sl * 8 + lane], gbp);
                            g_bar_prev_tmp[lane] = gbp;
                        }
                        float nsq = warp_sum32((lane < 8) ? (F.vec_a[lane] * F.vec_a[lane]) : 0.0f);
                        float nrm = sqrtf(nsq);
                        float denom = (nrm > 1e-6f) ? nrm : 1e-6f;
                        if (lane < 8) g_hat_tmp[lane] = F.vec_a[lane] / denom;
                        float cos_g = warp_sum32((lane < 8) ? (g_bar_prev_tmp[lane] * g_hat_tmp[lane]) : 0.0f);
                        float diff = cos_g - 0.35f;
                        float lam_coh = (diff > 0.0f) ? expf(-2.5f * diff) : 1.0f;

                        if (lane < 8) {
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) F.lam_P[lane][j] = 0.5f * (F.lam_D[lane][j] + F.lam_D[j][lane]);
                        }
                        __syncwarp(0xffffffffu);
                        float d_lcoh_row = 0.0f;
                        if (lane < 8) {
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                float ge = (lane == j) ? gamma_prior : 0.0f;
                                float lpr = F.lam_A[lane][j];
                                d_lcoh_row = fmaf(F.lam_P[lane][j], lpr - ge, d_lcoh_row);
                                F.lam_B[lane][j] = lam_coh * F.lam_P[lane][j];
                            }
                        }
                        float d_lam_coh = warp_sum32((lane < 8) ? d_lcoh_row : 0.0f);
                        float d_cos_g = (diff > 0.0f) ? (-2.5f * lam_coh * d_lam_coh) : 0.0f;

                        if (lane < 8) {
                            float d_dg = 0.0f;
                            #pragma unroll
                            for (int d = 0; d < 8; ++d) d_dg = fmaf(local_tape[ls].d_prev_st_in[d], d_g_bar[d * 8 + lane], d_dg);
                            F.vec_b[lane] = d_cos_g * g_bar_prev_tmp[lane] + 0.3f * d_dg;
                            F.vec_c[lane] = d_cos_g * g_hat_tmp[lane] - 0.3f * d_dg;
                        }
                        if (lane < 8) {
                            int d = lane;
                            float add_d = 0.0f;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                add_d = fmaf(d_g_bar[d * 8 + k], 0.3f * (g_hat_tmp[k] - g_bar_prev_tmp[k]), add_d);
                                add_d = fmaf(F.vec_c[k], snap_gb[d * 8 + k], add_d);
                            }
                            F.d_d_prev_st[d] += add_d;
                        }
                        float dot_gh = warp_sum32((lane < 8) ? (g_hat_tmp[lane] * F.vec_b[lane]) : 0.0f);
                        if (lane < 8) {
                            F.vec_d[lane] = (nrm > 1e-6f) ? ((F.vec_b[lane] - g_hat_tmp[lane] * dot_gh) / nrm) : (F.vec_b[lane] / 1e-6f);
                        }
                    }
                    __syncthreads();
                    if (tid < 64) {
                        int d = tid >> 3, k = tid & 7;
                        d_g_bar[d * 8 + k] += local_tape[ls].d_prev_st_in[d] * F.vec_c[k];
                    }
                    if (tid < 32) {
                        float derr = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) derr = fmaf(local_tape[ls].jac_prev_in[tid][k], F.vec_d[k], derr);
                        d_v_seq[bt_idx * 32 + tid] += derr;
                        F.d_v_prev[tid] -= derr;
                    }
                    for (int idx = tid; idx < 256; idx += 128) {
                        int d = idx >> 3, k = idx & 7;
                        F.d_jac_prev[d][k] += (v_seq[bt_idx * 32 + d] - local_tape[ls].v_prev_in[d]) * F.vec_d[k];
                    }
                    __syncthreads();
                } else if (use_congruent_decay) {
                    if (warp == 0) {
                        warp_congruent_bwd(F.lam_A, F.lam_D, theta_q_h, lambda_eq, F.lam_B, F.d_theta_q_loc, lane);
                    }
                    __syncthreads();
                } else if (use_vec_riccati) {
                    if (tid < 64) {
                        int r = tid >> 3, c = tid & 7;
                        F.lam_P[r][c] = lam_p_buf[ls * 36 + sym_idx(r, c)];
                    }
                    __syncthreads();
                    if (warp == 0) {
                        warp_riccati_bwd(
                            F.lam_A, F.lam_P, F.lam_D, theta_q_h, beta_t,
                            F.lam_B, F.d_theta_q_loc, F.d_beta_tmp,
                            F.lam_L,
                            *reinterpret_cast<float (*)[8][8]>(&F.u.m.d_x[0][0]),
                            *reinterpret_cast<float (*)[8][8]>(&F.u.m.scr_x[0][0]),
                            lane
                        );
                    }
                    __syncthreads();
                } else {
                    if (tid < 64) {
                        int r = tid >> 3, c = tid & 7;
                        F.lam_B[r][c] = 0.5f * (F.lam_D[r][c] + F.lam_D[c][r]);
                    }
                    __syncthreads();
                }

                if (has_beta && tid == 0) d_beta[bt_idx] += F.d_beta_tmp;

                // 1d. Accumulate d_lam_p_raw_from_lam_p (F.lam_B) into F.d_lam_slots
                for (int idx = tid; idx < 8 * 36; idx += 128) {
                    int d = idx / 36, si = idx % 36, r, c;
                    sym_rc(si, r, c);
                    float mult = (r == c) ? 1.0f : 2.0f;
                    F.d_lam_slots[d][si] += local_tape[ls].d_prev_st_in[d] * mult * F.lam_B[r][c];
                }
                if (tid < 8) {
                    int d = tid;
                    float dot = 0.0f;
                    for (int si = 0; si < 36; ++si) {
                        int r, c; sym_rc(si, r, c);
                        float mult = (r == c) ? 1.0f : 2.0f;
                        float tot = F.lam_B[r][c] + F.lam_C[r][c];
                        dot = fmaf(tot * mult, snap_lam[d * 36 + si], dot);
                    }
                    F.d_d_prev_st[d] += dot;
                }
                __syncthreads();
            }
        }
    }

    if (has_init_state) {
        if (tid < 64) {
            d_mu_slots_0[bh * 64 + tid] = F.d_mu_slots[tid >> 3][tid & 7];
            if (control_mode) d_g_bar_0[bh * 64 + tid] = d_g_bar[tid];
            else d_g_bar_0[bh * 64 + tid] = d_g_bar_T[bh * 64 + tid];
        }
        for (int idx = tid; idx < 512; idx += 128) {
            int d = idx >> 6, rem_v = idx & 63, r = rem_v >> 3, c = rem_v & 7;
            int si = sym_idx(r, c);
            float val = (r == c) ? F.d_lam_slots[d][si] : (0.5f * F.d_lam_slots[d][si]);
            d_lam_slots_0[bh * 512 + idx] = val;
        }
        if (tid < 32) d_v_prev_0[bh * 32 + tid] = F.d_v_prev[tid];
        for (int idx = tid; idx < 256; idx += 128) d_jac_prev_0[bh * 256 + idx] = F.d_jac_prev[idx >> 3][idx & 7];
        if (tid < 8) d_d_prev_st_0[bh * 8 + tid] = F.d_d_prev_st[tid];
        if (tid < 64) {
            int r = tid >> 3, c = tid & 7;
            float dl0 = 0.5f * (d_lam_last_out[bh * 64 + r * 8 + c] + d_lam_last_out[bh * 64 + c * 8 + r]);
            if (last_valid_t_global < 0 && r == c && r < 4 && use_josephson_snap) {
                dl0 += F.d_lam_last_diag[r];
            }
            d_lam_last_0[bh * 64 + tid] = (last_valid_t_global < 0) ? dl0 : 0.0f;
        }
    }

    if (tid < 8) d_theta_q_per_bh[bh * 8 + tid] = F.d_theta_q_loc[tid];
    if (tid < 4) d_eta_per_bh[bh * 4 + tid] = F.d_eta_crys_loc[tid];
    if (tid == 0) d_gamma_per_bh[bh] = F.d_gamma_attn_loc;
}

// ------------------------------------------------------------------------------
// Op 2: Multi-Head Segment-Checkpointed HybridKVRingSnap Forward + Backward
// ------------------------------------------------------------------------------

struct alignas(16) KVCkpt {
    float k_tape[MAX_M_KV][D_KV]; // 2048 B
    float v_tape[MAX_M_KV][D_KV]; // 2048 B
    float filled[MAX_M_KV];       // 64 B
    float ptr[MAX_M_KV];          // 64 B -> 4224 B
};

extern "C" __global__ void kv_ring_fwd_kernel(
    int B, int H_cab, int T, int M, int ckpt_stride, int num_chunks, int save_ckpt_flag,
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ g_all,
    const unsigned char* __restrict__ valid_blk,
    const float* __restrict__ k_tape_0,
    const float* __restrict__ v_tape_0,
    const float* __restrict__ filled_0,
    const float* __restrict__ ptr_0,
    float* __restrict__ out_seq,
    float* __restrict__ k_tape_T,
    float* __restrict__ v_tape_T,
    float* __restrict__ filled_T,
    float* __restrict__ ptr_T,
    KVCkpt* __restrict__ ckpt_buf
) {
    int bh = blockIdx.x;
    if (bh >= B * H_cab) return;
    int b = bh / H_cab;
    int tid = threadIdx.x;
    int lane = tid & 31;
    float inv_sqrt = 1.0f / sqrtf((float)D_KV);

    __shared__ KVCkpt S;
    __shared__ float qv[D_KV], kv[D_KV], vv[D_KV], attn[MAX_M_KV];

    for (int idx = tid; idx < M * D_KV; idx += 32) {
        int m = idx >> 5, d = idx & 31;
        S.k_tape[m][d] = k_tape_0[bh * M * D_KV + idx];
        S.v_tape[m][d] = v_tape_0[bh * M * D_KV + idx];
    }
    if (tid < M) {
        S.filled[tid] = filled_0[bh * M + tid];
        S.ptr[tid] = ptr_0[bh * M + tid];
    }
    __syncwarp(0xffffffffu);

    for (int t = 0; t < T; ++t) {
        if (save_ckpt_flag && (t % ckpt_stride) == 0) {
            int c = t / ckpt_stride;
            KVCkpt* dst = &ckpt_buf[bh * num_chunks + c];
            for (int idx = tid; idx < M * D_KV; idx += 32) {
                int m = idx >> 5, d = idx & 31;
                dst->k_tape[m][d] = S.k_tape[m][d];
                dst->v_tape[m][d] = S.v_tape[m][d];
            }
            if (tid < M) {
                dst->filled[tid] = S.filled[tid];
                dst->ptr[tid] = S.ptr[tid];
            }
        }
        __syncwarp(0xffffffffu);

        int bt = bh * T + t;
        qv[lane] = q_all[bt * D_KV + lane];
        kv[lane] = k_all[bt * D_KV + lane];
        vv[lane] = v_all[bt * D_KV + lane];
        __syncwarp(0xffffffffu);

        float mx = -1e30f;
        float sc_m = 0.0f;
        for (int m = 0; m < M; ++m) {
            float dot = warp_sum32(qv[lane] * S.k_tape[m][lane]) * inv_sqrt;
            float f_m = S.filled[m];
            float f_safe = (f_m > 1e-8f) ? f_m : 1e-8f;
            float sc = dot + logf(f_safe);
            if (lane == m) sc_m = sc;
            if (sc > mx) mx = sc;
        }
        float e_m = (lane < M) ? expf(sc_m - mx) : 0.0f;
        float esum = warp_sum32(e_m);
        if (lane < M) attn[lane] = e_m / esum;
        __syncwarp(0xffffffffu);

        float out_d = 0.0f;
        for (int m = 0; m < M; ++m) out_d = fmaf(attn[m], S.v_tape[m][lane], out_d);
        out_seq[bt * D_KV + lane] = out_d;

        if (valid_blk[b * T + t] != 0) {
            float gt = g_all[bt];
            float ptr_prev = (lane < M) ? S.ptr[lane] : 0.0f;
            for (int m = 0; m < M; ++m) {
                float w = gt * S.ptr[m];
                S.k_tape[m][lane] = S.k_tape[m][lane] * (1.0f - w) + w * kv[lane];
                S.v_tape[m][lane] = S.v_tape[m][lane] * (1.0f - w) + w * vv[lane];
            }
            int prev_idx = (lane == 0) ? (M - 1) : ((lane < M) ? (lane - 1) : 0);
            float p_roll = __shfl_sync(0xffffffffu, ptr_prev, prev_idx);
            if (lane < M) {
                float w = gt * ptr_prev;
                S.filled[lane] = S.filled[lane] * (1.0f - w) + w;
                S.ptr[lane] = (1.0f - gt) * ptr_prev + gt * p_roll;
            }
        }
        __syncwarp(0xffffffffu);
    }

    for (int idx = tid; idx < M * D_KV; idx += 32) {
        int m = idx >> 5, d = idx & 31;
        k_tape_T[bh * M * D_KV + idx] = S.k_tape[m][d];
        v_tape_T[bh * M * D_KV + idx] = S.v_tape[m][d];
    }
    if (tid < M) {
        filled_T[bh * M + tid] = S.filled[tid];
        ptr_T[bh * M + tid] = S.ptr[tid];
    }
}

extern "C" __global__ void kv_ring_bwd_kernel(
    int B, int H_cab, int T, int M, int ckpt_stride, int num_chunks,
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ g_all,
    const unsigned char* __restrict__ valid_blk,
    const KVCkpt* __restrict__ ckpt_buf,
    const float* __restrict__ d_out_seq,
    const float* __restrict__ d_k_tape_T,
    const float* __restrict__ d_v_tape_T,
    const float* __restrict__ d_filled_T,
    const float* __restrict__ d_ptr_T,
    float* __restrict__ d_q_all,
    float* __restrict__ d_k_all,
    float* __restrict__ d_v_all,
    float* __restrict__ d_g_all,
    float* __restrict__ d_k_tape_0,
    float* __restrict__ d_v_tape_0,
    float* __restrict__ d_filled_0,
    float* __restrict__ d_ptr_0
) {
    int bh = blockIdx.x;
    if (bh >= B * H_cab) return;
    int b = bh / H_cab;
    int tid = threadIdx.x;
    int lane = tid & 31;
    float inv_sqrt = 1.0f / sqrtf((float)D_KV);

    extern __shared__ unsigned char smem_raw[];
    int n_sub = (ckpt_stride + 3) / 4;
    KVCkpt* sub_ckpt = reinterpret_cast<KVCkpt*>(smem_raw);
    KVCkpt* local_snaps = reinterpret_cast<KVCkpt*>(smem_raw + (size_t)n_sub * sizeof(KVCkpt));
    KVCkpt* rep = reinterpret_cast<KVCkpt*>(smem_raw + (size_t)(n_sub + 4) * sizeof(KVCkpt));
    KVCkpt* dS = reinterpret_cast<KVCkpt*>(smem_raw + (size_t)(n_sub + 5) * sizeof(KVCkpt));
    float* vec_buf = reinterpret_cast<float*>(smem_raw + (size_t)(n_sub + 6) * sizeof(KVCkpt));
    float* qv = vec_buf;
    float* kv = vec_buf + 32;
    float* vv = vec_buf + 64;
    float* dout = vec_buf + 96;
    float* attn = vec_buf + 128;
    float* d_w = vec_buf + 144;
    float* d_s = vec_buf + 160;
    float* d_u = vec_buf + 176;
    float* d_ptr_next = vec_buf + 192;

    for (int idx = tid; idx < M * D_KV; idx += 32) {
        int m = idx >> 5, d = idx & 31;
        dS->k_tape[m][d] = d_k_tape_T[bh * M * D_KV + idx];
        dS->v_tape[m][d] = d_v_tape_T[bh * M * D_KV + idx];
    }
    if (tid < M) {
        dS->filled[tid] = d_filled_T[bh * M + tid];
        dS->ptr[tid] = d_ptr_T[bh * M + tid];
    }
    __syncwarp(0xffffffffu);

    for (int ch = num_chunks - 1; ch >= 0; --ch) {
        int t_start = ch * ckpt_stride;
        int n_steps = T - t_start;
        if (n_steps > ckpt_stride) n_steps = ckpt_stride;

        const KVCkpt* src = &ckpt_buf[bh * num_chunks + ch];
        for (int idx = tid; idx < M * D_KV; idx += 32) {
            int m = idx >> 5, d = idx & 31;
            rep->k_tape[m][d] = src->k_tape[m][d];
            rep->v_tape[m][d] = src->v_tape[m][d];
        }
        if (tid < M) {
            rep->filled[tid] = src->filled[tid];
            rep->ptr[tid] = src->ptr[tid];
        }
        __syncwarp(0xffffffffu);

        for (int s = 0; s < n_steps; ++s) {
            if ((s & 3) == 0) {
                int sb = s >> 2;
                for (int idx = tid; idx < M * D_KV; idx += 32) {
                    int m = idx >> 5, d = idx & 31;
                    sub_ckpt[sb].k_tape[m][d] = rep->k_tape[m][d];
                    sub_ckpt[sb].v_tape[m][d] = rep->v_tape[m][d];
                }
                if (tid < M) {
                    sub_ckpt[sb].filled[tid] = rep->filled[tid];
                    sub_ckpt[sb].ptr[tid] = rep->ptr[tid];
                }
            }
            int t = t_start + s;
            int bt = bh * T + t;
            if (valid_blk[b * T + t] != 0) {
                float k_s = k_all[bt * D_KV + lane];
                float v_s = v_all[bt * D_KV + lane];
                float gt = g_all[bt];
                float ptr_prev = (lane < M) ? rep->ptr[lane] : 0.0f;
                for (int m = 0; m < M; ++m) {
                    float w = gt * rep->ptr[m];
                    rep->k_tape[m][lane] = rep->k_tape[m][lane] * (1.0f - w) + w * k_s;
                    rep->v_tape[m][lane] = rep->v_tape[m][lane] * (1.0f - w) + w * v_s;
                }
                int prev_idx = (lane == 0) ? (M - 1) : ((lane < M) ? (lane - 1) : 0);
                float p_roll = __shfl_sync(0xffffffffu, ptr_prev, prev_idx);
                if (lane < M) {
                    float w = gt * ptr_prev;
                    rep->filled[lane] = rep->filled[lane] * (1.0f - w) + w;
                    rep->ptr[lane] = (1.0f - gt) * ptr_prev + gt * p_roll;
                }
            }
            __syncwarp(0xffffffffu);
        }

        int max_sb = (n_steps - 1) >> 2;
        for (int sb = max_sb; sb >= 0; --sb) {
            int s0 = sb * 4;
            int s1 = s0 + 4;
            if (s1 > n_steps) s1 = n_steps;

            for (int idx = tid; idx < M * D_KV; idx += 32) {
                int m = idx >> 5, d = idx & 31;
                local_snaps[0].k_tape[m][d] = sub_ckpt[sb].k_tape[m][d];
                local_snaps[0].v_tape[m][d] = sub_ckpt[sb].v_tape[m][d];
            }
            if (tid < M) {
                local_snaps[0].filled[tid] = sub_ckpt[sb].filled[tid];
                local_snaps[0].ptr[tid] = sub_ckpt[sb].ptr[tid];
            }
            __syncwarp(0xffffffffu);

            for (int ss = s0; ss < s1 - 1; ++ss) {
                int ls = ss - s0;
                int t_ss = t_start + ss;
                int bt = bh * T + t_ss;
                if (valid_blk[b * T + t_ss] == 0) {
                    for (int idx = tid; idx < M * D_KV; idx += 32) {
                        int m = idx >> 5, d = idx & 31;
                        local_snaps[ls + 1].k_tape[m][d] = local_snaps[ls].k_tape[m][d];
                        local_snaps[ls + 1].v_tape[m][d] = local_snaps[ls].v_tape[m][d];
                    }
                    if (tid < M) {
                        local_snaps[ls + 1].filled[tid] = local_snaps[ls].filled[tid];
                        local_snaps[ls + 1].ptr[tid] = local_snaps[ls].ptr[tid];
                    }
                } else {
                    float k_s = k_all[bt * D_KV + lane];
                    float v_s = v_all[bt * D_KV + lane];
                    float gt = g_all[bt];
                    float ptr_prev = (lane < M) ? local_snaps[ls].ptr[lane] : 0.0f;
                    for (int m = 0; m < M; ++m) {
                        float w = gt * local_snaps[ls].ptr[m];
                        local_snaps[ls + 1].k_tape[m][lane] = local_snaps[ls].k_tape[m][lane] * (1.0f - w) + w * k_s;
                        local_snaps[ls + 1].v_tape[m][lane] = local_snaps[ls].v_tape[m][lane] * (1.0f - w) + w * v_s;
                    }
                    int prev_idx = (lane == 0) ? (M - 1) : ((lane < M) ? (lane - 1) : 0);
                    float p_roll = __shfl_sync(0xffffffffu, ptr_prev, prev_idx);
                    if (lane < M) {
                        float w = gt * ptr_prev;
                        local_snaps[ls + 1].filled[lane] = local_snaps[ls].filled[lane] * (1.0f - w) + w;
                        local_snaps[ls + 1].ptr[lane] = (1.0f - gt) * ptr_prev + gt * p_roll;
                    }
                }
                __syncwarp(0xffffffffu);
            }

            for (int s = s1 - 1; s >= s0; --s) {
                int ls = s - s0;
                int t = t_start + s;
                int bt = bh * T + t;
                int val = (valid_blk[b * T + t] != 0) ? 1 : 0;
                KVCkpt& pre = local_snaps[ls];

                qv[lane] = q_all[bt * D_KV + lane];
                kv[lane] = k_all[bt * D_KV + lane];
                vv[lane] = v_all[bt * D_KV + lane];
                dout[lane] = d_out_seq[bt * D_KV + lane];
                __syncwarp(0xffffffffu);

                float mx = -1e30f;
                float sc_m = 0.0f;
                for (int m = 0; m < M; ++m) {
                    float dot = warp_sum32(qv[lane] * pre.k_tape[m][lane]) * inv_sqrt;
                    float f_m = pre.filled[m];
                    float f_safe = (f_m > 1e-8f) ? f_m : 1e-8f;
                    float sc = dot + logf(f_safe);
                    if (lane == m) sc_m = sc;
                    if (sc > mx) mx = sc;
                }
                float e_m = (lane < M) ? expf(sc_m - mx) : 0.0f;
                float esum = warp_sum32(e_m);
                if (lane < M) attn[lane] = e_m / esum;
                __syncwarp(0xffffffffu);

                if (val) {
                    float gt = g_all[bt];
                    float dk_out = 0.0f, dv_out = 0.0f;
                    float dg_acc = 0.0f;
                    for (int m = 0; m < M; ++m) {
                        float u_m = gt * pre.ptr[m];
                        float dk_m = dS->k_tape[m][lane];
                        float dv_m = dS->v_tape[m][lane];
                        dk_out = fmaf(u_m, dk_m, dk_out);
                        dv_out = fmaf(u_m, dv_m, dv_out);
                        float du_kv = warp_sum32(dk_m * (kv[lane] - pre.k_tape[m][lane]) + dv_m * (vv[lane] - pre.v_tape[m][lane]));
                        if (lane == m) d_u[m] = du_kv + dS->filled[m] * (1.0f - pre.filled[m]);
                        dS->k_tape[m][lane] = (1.0f - u_m) * dk_m;
                        dS->v_tape[m][lane] = (1.0f - u_m) * dv_m;
                    }
                    d_k_all[bt * D_KV + lane] = dk_out;
                    d_v_all[bt * D_KV + lane] = dv_out;
                    __syncwarp(0xffffffffu);
                    if (lane < M) d_ptr_next[lane] = dS->ptr[lane];
                    __syncwarp(0xffffffffu);
                    if (lane < M) {
                        int m = lane;
                        float u_m = gt * pre.ptr[m];
                        int prev_m = (m == 0) ? (M - 1) : (m - 1);
                        int next_m = (m == M - 1) ? 0 : (m + 1);
                        dg_acc = d_u[m] * pre.ptr[m] + d_ptr_next[m] * (pre.ptr[prev_m] - pre.ptr[m]);
                        dS->filled[m] = (1.0f - u_m) * dS->filled[m];
                        dS->ptr[m] = gt * d_u[m] + (1.0f - gt) * d_ptr_next[m] + gt * d_ptr_next[next_m];
                    }
                    float dg_tot = warp_sum32((lane < M) ? dg_acc : 0.0f);
                    if (lane == 0) d_g_all[bt] = dg_tot;
                } else {
                    d_k_all[bt * D_KV + lane] = 0.0f;
                    d_v_all[bt * D_KV + lane] = 0.0f;
                    if (lane == 0) d_g_all[bt] = 0.0f;
                }
                __syncwarp(0xffffffffu);

                for (int m = 0; m < M; ++m) {
                    float dw_m = warp_sum32(dout[lane] * pre.v_tape[m][lane]);
                    if (lane == m) d_w[m] = dw_m;
                    dS->v_tape[m][lane] += attn[m] * dout[lane];
                }
                __syncwarp(0xffffffffu);
                float wd_sum = warp_sum32((lane < M) ? (attn[lane] * d_w[lane]) : 0.0f);
                if (lane < M) d_s[lane] = attn[lane] * (d_w[lane] - wd_sum);
                __syncwarp(0xffffffffu);

                float dq_out = 0.0f;
                for (int m = 0; m < M; ++m) {
                    float dsm = inv_sqrt * d_s[m];
                    dq_out = fmaf(dsm, pre.k_tape[m][lane], dq_out);
                    dS->k_tape[m][lane] += dsm * qv[lane];
                }
                d_q_all[bt * D_KV + lane] = dq_out;
                if (lane < M) {
                    float fm = pre.filled[lane];
                    if (fm > 1e-8f) dS->filled[lane] += d_s[lane] / fm;
                }
                __syncwarp(0xffffffffu);
            }
        }
    }

    for (int idx = tid; idx < M * D_KV; idx += 32) {
        int m = idx >> 5, d = idx & 31;
        d_k_tape_0[bh * M * D_KV + idx] = dS->k_tape[m][d];
        d_v_tape_0[bh * M * D_KV + idx] = dS->v_tape[m][d];
    }
    if (tid < M) {
        d_filled_0[bh * M + tid] = dS->filled[tid];
        d_ptr_0[bh * M + tid] = dS->ptr[tid];
    }
}
"""


# ==============================================================================
# NVRTC + C++ Driver Extension
# ==============================================================================


def _find_cu13_paths() -> tuple[str, str]:
    import nvidia.cu13

    cu13_dir = list(nvidia.cu13.__path__)[0]
    nvrtc_path = os.path.join(cu13_dir, "lib", "libnvrtc.so.13")
    inc_path = os.path.join(cu13_dir, "include")
    if not os.path.exists(nvrtc_path):
        raise FileNotFoundError(f"Missing libnvrtc.so.13 at {nvrtc_path}")
    return nvrtc_path, inc_path


def _compile_cubin_nvrtc(src: str, arch: str) -> bytes:
    nvrtc_path, _ = _find_cu13_paths()
    lib = ctypes.CDLL(nvrtc_path)
    lib.nvrtcGetErrorString.restype = ctypes.c_char_p
    lib.nvrtcGetErrorString.argtypes = [ctypes.c_int]

    def _chk(res: int, prog: ctypes.c_void_p | None = None) -> None:
        if res != 0:
            err = lib.nvrtcGetErrorString(res).decode("utf-8", errors="replace")
            log_txt = ""
            if prog is not None:
                lsz = ctypes.c_size_t(0)
                if lib.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz)) == 0 and lsz.value > 1:
                    buf = ctypes.create_string_buffer(lsz.value)
                    lib.nvrtcGetProgramLog(prog, buf)
                    log_txt = "\n" + buf.value.decode("utf-8", errors="replace")
            raise RuntimeError(f"NVRTC failed ({res}: {err}){log_txt}")

    prog = ctypes.c_void_p()
    src_b = src.encode("utf-8")
    _chk(lib.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"persistent_cabinet_snap.cu", 0, None, None))
    try:
        opts = [
            f"--gpu-architecture={arch}".encode("utf-8"),
            b"--std=c++17",
        ]
        opts_arr = (ctypes.c_char_p * len(opts))(*opts)
        _chk(lib.nvrtcCompileProgram(prog, len(opts), opts_arr), prog)
        cubin_sz = ctypes.c_size_t(0)
        _chk(lib.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz)), prog)
        cubin_buf = ctypes.create_string_buffer(cubin_sz.value)
        _chk(lib.nvrtcGetCUBIN(prog, cubin_buf), prog)
        return cubin_buf.raw[: cubin_sz.value]
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))


def _get_cpp_ext() -> Any:
    global _CPP_EXT
    if _CPP_EXT is not None:
        return _CPP_EXT
    from torch.utils.cpp_extension import load_inline

    _, inc_path = _find_cu13_paths()
    cpp_src = r"""
#include <cuda.h>
#include <torch/extension.h>
#include <stdexcept>
#include <string>
#include <vector>

static void chk_cu(CUresult r, const char* msg) {
    if (r != CUDA_SUCCESS) {
        const char* es = nullptr;
        cuGetErrorString(r, &es);
        throw std::runtime_error(std::string(msg) + ": " + (es ? es : "unknown"));
    }
}

int64_t load_cubin_module(const std::string& cubin) {
    chk_cu(cuInit(0), "cuInit");
    CUmodule mod = nullptr;
    chk_cu(cuModuleLoadData(&mod, cubin.data()), "cuModuleLoadData");
    return reinterpret_cast<int64_t>(mod);
}

int64_t get_kernel_func(int64_t mod_ptr, const std::string& name) {
    CUfunction fn = nullptr;
    chk_cu(cuModuleGetFunction(&fn, reinterpret_cast<CUmodule>(mod_ptr), name.c_str()), "cuModuleGetFunction");
    return reinterpret_cast<int64_t>(fn);
}

void set_func_max_smem(int64_t fn_ptr, int smem_bytes) {
    chk_cu(cuFuncSetAttribute(
        reinterpret_cast<CUfunction>(fn_ptr),
        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        smem_bytes
    ), "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)");
}

void launch_kernel_raw(
    int64_t fn_ptr,
    int64_t stream_ptr,
    int grid_x,
    int block_x,
    int smem_bytes,
    const std::vector<int>& i_args,
    const std::vector<float>& f_args,
    const std::vector<int64_t>& p_args
) {
    std::vector<int> iv = i_args;
    std::vector<float> fv = f_args;
    std::vector<void*> pv(p_args.size());
    for (size_t k = 0; k < p_args.size(); ++k) pv[k] = reinterpret_cast<void*>(p_args[k]);

    std::vector<void*> args;
    args.reserve(iv.size() + fv.size() + pv.size());
    for (size_t k = 0; k < iv.size(); ++k) args.push_back(&iv[k]);
    for (size_t k = 0; k < fv.size(); ++k) args.push_back(&fv[k]);
    for (size_t k = 0; k < pv.size(); ++k) args.push_back(&pv[k]);

    chk_cu(cuLaunchKernel(
        reinterpret_cast<CUfunction>(fn_ptr),
        grid_x, 1, 1,
        block_x, 1, 1,
        smem_bytes,
        reinterpret_cast<CUstream>(stream_ptr),
        args.data(),
        nullptr
    ), "cuLaunchKernel");
}
"""
    _CPP_EXT = load_inline(
        name="imm_persistent_cabinet_snap_v121_ext",
        cpp_sources=[cpp_src],
        functions=["load_cubin_module", "get_kernel_func", "set_func_max_smem", "launch_kernel_raw"],
        extra_include_paths=[inc_path],
        extra_ldflags=["-lcuda"],
        with_cuda=False,
    )
    return _CPP_EXT


def _get_kernels(dev: torch.device) -> tuple[Any, dict[str, int]]:
    maj, min_ = torch.cuda.get_device_capability(dev)
    arch = f"sm_{maj}{min_}"
    hsh = hashlib.sha256(_CUDA_SNAP_SRC.encode("utf-8")).hexdigest()[:16]
    key = (arch, hsh)
    if key in _MOD_CACHE:
        return _get_cpp_ext(), _MOD_CACHE[key]

    _ = torch.empty(1, device=dev)
    ext = _get_cpp_ext()
    cubin = _compile_cubin_nvrtc(_CUDA_SNAP_SRC, arch)
    mod_ptr = ext.load_cubin_module(cubin)
    names = [
        "cabinet_fwd_kernel",
        "cabinet_bwd_kernel",
        "kv_ring_fwd_kernel",
        "kv_ring_bwd_kernel",
    ]
    fns = {nm: ext.get_kernel_func(mod_ptr, nm) for nm in names}
    ext.set_func_max_smem(fns["cabinet_bwd_kernel"], 65536)
    ext.set_func_max_smem(fns["kv_ring_bwd_kernel"], 65536)
    _MOD_CACHE[key] = fns
    return ext, fns


def cabinet_bwd_smem_bytes(
    ckpt_stride: int,
    n_iters: int,
    use_congruent_decay: bool = True,
    use_vec_riccati: bool = True,
    control_mode: bool = False,
) -> int:
    """Compute exact dynamic shared memory bytes for cabinet_bwd_kernel."""
    fixed_bytes = 12928  # sizeof(BwdFixed)
    n_sub = (ckpt_stride + 3) // 4
    n_sub_rem = max(0, n_sub - 1)
    sub_stride = 2880 if control_mode else 2624
    snap_stride = 1664 if control_mode else 1408
    tape_bytes = 4 * 1392
    lam_p_bytes = (4 * 36 * 4) if (not control_mode and not use_congruent_decay and use_vec_riccati) else 0
    ctrl_bytes = 320 if control_mode else 0
    gn_bytes = (4 * 32 * 4) if n_iters > 1 else 0
    return (
        fixed_bytes
        + n_sub_rem * sub_stride
        + 4 * snap_stride
        + tape_bytes
        + lam_p_bytes
        + ctrl_bytes
        + gn_bytes
    )


def kv_bwd_smem_bytes(ckpt_stride: int) -> int:
    n_sub = (ckpt_stride + 3) // 4
    ckpt_bytes = 4224
    vec_bytes = 256 * 4
    return (n_sub + 6) * ckpt_bytes + vec_bytes


# ==============================================================================
# Op 1: PersistentCabinetSnapAutograd
# ==============================================================================


class PersistentCabinetSnapAutograd(torch.autograd.Function):
    """Segment-checkpointed multi-head IEEE FP32 Forward + Backward Snap Cabinet op."""

    @staticmethod
    def forward(
        ctx: Any,
        v_seq: torch.Tensor,
        v0_seq: torch.Tensor,
        alpha: torch.Tensor,
        erase_logit: torch.Tensor,
        p_anc: torch.Tensor,
        route_st: torch.Tensor,
        valid_blk: torch.Tensor,
        torus_theta: torch.Tensor,
        g_roots: torch.Tensor,
        w_xattn_q: torch.Tensor,
        w_xattn_k: torch.Tensor,
        w_xattn_v: torch.Tensor,
        gamma_attn: torch.Tensor,
        theta_q: torch.Tensor,
        eta_crys: torch.Tensor | None,
        c_cb: torch.Tensor | None,
        p_cb: torch.Tensor | None,
        phi: torch.Tensor | None,
        psi: torch.Tensor | None,
        beta: torch.Tensor | None,
        mu_slots_0: torch.Tensor | None,
        lam_slots_0: torch.Tensor | None,
        g_bar_0: torch.Tensor | None,
        v_prev_0: torch.Tensor | None,
        jac_prev_0: torch.Tensor | None,
        d_prev_st_0: torch.Tensor | None,
        lam_last_0: torch.Tensor | None,
        started_0: torch.Tensor | None,
        use_u1_sinks: bool,
        use_mid_xattn: bool,
        use_vec_riccati: bool,
        use_congruent_decay: bool,
        use_cayley_schur: bool,
        use_josephson_snap: bool,
        use_bilinear_coupling: bool,
        control_mode: bool,
        n_iters: int,
        gamma_prior: float,
        lambda_eq: float,
        damping: float,
        ckpt_stride: int,
        allow_ckpt: bool,
    ) -> tuple[torch.Tensor, ...]:
        enforce_strict_fp32()
        assert ckpt_stride in (8, 16, 32), f"ckpt_stride must be 8, 16, or 32; got {ckpt_stride}"
        assert n_iters in (1, 3), f"n_iters must be 1 or 3; got {n_iters}"
        assert v_seq.dim() == 4, f"Expected [B, H_cab, T, 32], got {tuple(v_seq.shape)}"
        dev = v_seq.device
        b, h_cab, t_len, _ = v_seq.shape
        bh = b * h_cab
        num_chunks = max(1, (t_len + ckpt_stride - 1) // ckpt_stride)

        v_seq_c = v_seq.contiguous()
        v0_seq_c = v0_seq.contiguous()
        alpha_c = alpha.contiguous()
        el_c = erase_logit.contiguous()
        pa_c = p_anc.contiguous()
        route_c = route_st.contiguous()
        val_u8 = valid_blk.to(dtype=torch.uint8).contiguous()
        torus_c = torus_theta.contiguous()
        z_roots, w_roots = build_schur_buffers(g_roots)
        wq_c = w_xattn_q.contiguous()
        wk_c = w_xattn_k.contiguous()
        wv_c = w_xattn_v.contiguous()
        gam_c = gamma_attn.reshape(h_cab).contiguous()
        tq_c = theta_q.contiguous()
        has_eta = eta_crys is not None
        eta_c = eta_crys.contiguous() if eta_crys is not None else torch.zeros(h_cab, 4, device=dev, dtype=torch.float32)

        has_beta = beta is not None
        beta_c = beta.reshape(b, h_cab, t_len).contiguous() if beta is not None else torch.empty(0, device=dev, dtype=torch.float32)
        ccb_c = c_cb.contiguous() if (use_u1_sinks and c_cb is not None) else torch.empty(0, device=dev, dtype=torch.float32)
        pcb_c = p_cb.contiguous() if (use_u1_sinks and p_cb is not None) else torch.empty(0, device=dev, dtype=torch.float32)
        phi_c = phi.contiguous() if (use_bilinear_coupling and phi is not None) else torch.empty(0, device=dev, dtype=torch.float32)
        psi_c = psi.contiguous() if (use_bilinear_coupling and psi is not None) else torch.empty(0, device=dev, dtype=torch.float32)

        has_init = mu_slots_0 is not None
        if has_init:
            assert lam_slots_0 is not None and g_bar_0 is not None and v_prev_0 is not None
            assert jac_prev_0 is not None and d_prev_st_0 is not None and lam_last_0 is not None and started_0 is not None
            mu0_c = mu_slots_0.contiguous()
            lam0_c = lam_slots_0.contiguous()
            gb0_c = g_bar_0.contiguous()
            vp0_c = v_prev_0.contiguous()
            jp0_c = jac_prev_0.contiguous()
            dp0_c = d_prev_st_0.contiguous()
            ll0_c = lam_last_0.contiguous()
            st0_u8 = started_0.to(dtype=torch.uint8).contiguous()
        else:
            empty = torch.empty(0, device=dev, dtype=torch.float32)
            mu0_c = lam0_c = gb0_c = vp0_c = jp0_c = dp0_c = ll0_c = empty
            st0_u8 = torch.empty(0, device=dev, dtype=torch.uint8)

        v_hat_seq = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        v_last = torch.empty(b, h_cab, D_STATE, device=dev, dtype=torch.float32)
        jac_last = torch.empty(b, h_cab, D_STATE, K_STAGES, device=dev, dtype=torch.float32)
        lam_last = torch.empty(b, h_cab, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
        mu_slots_T = torch.empty(b, h_cab, K_CAB, K_STAGES, device=dev, dtype=torch.float32)
        lam_slots_T = torch.empty(b, h_cab, K_CAB, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
        g_bar_T = torch.empty(b, h_cab, K_CAB, K_STAGES, device=dev, dtype=torch.float32)
        v_prev_T = torch.empty(b, h_cab, D_STATE, device=dev, dtype=torch.float32)
        jac_prev_T = torch.empty(b, h_cab, D_STATE, K_STAGES, device=dev, dtype=torch.float32)
        d_prev_st_T = torch.empty(b, h_cab, K_CAB, device=dev, dtype=torch.float32)
        started_T_u8 = torch.empty(b, h_cab, device=dev, dtype=torch.uint8)
        last_valid_t = torch.empty(bh, device=dev, dtype=torch.int32)

        save_ckpt = 1 if (allow_ckpt and any(ctx.needs_input_grad)) else 0
        if save_ckpt:
            ckpt_buf = torch.empty((bh, num_chunks, 752), device=dev, dtype=torch.float32)
        else:
            ckpt_buf = torch.empty(1, device=dev, dtype=torch.float32)

        ext, fns = _get_kernels(dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        i_args = [
            b, h_cab, t_len, ckpt_stride, num_chunks, n_iters,
            int(use_u1_sinks), int(use_mid_xattn), int(use_vec_riccati), int(use_congruent_decay),
            int(use_cayley_schur), int(use_josephson_snap), int(use_bilinear_coupling), int(control_mode),
            int(has_beta), int(has_init), int(save_ckpt),
        ]
        f_args = [float(gamma_prior), float(lambda_eq), float(damping)]
        p_args = [
            v_seq_c.data_ptr(), v0_seq_c.data_ptr(), alpha_c.data_ptr(), el_c.data_ptr(), pa_c.data_ptr(),
            ccb_c.data_ptr(), pcb_c.data_ptr(), phi_c.data_ptr(), psi_c.data_ptr(), beta_c.data_ptr(),
            route_c.data_ptr(), val_u8.data_ptr(), torus_c.data_ptr(), z_roots.data_ptr(), w_roots.data_ptr(),
            wq_c.data_ptr(), wk_c.data_ptr(), wv_c.data_ptr(), gam_c.data_ptr(), tq_c.data_ptr(), eta_c.data_ptr(),
            mu0_c.data_ptr(), lam0_c.data_ptr(), gb0_c.data_ptr(), vp0_c.data_ptr(),
            jp0_c.data_ptr(), dp0_c.data_ptr(), ll0_c.data_ptr(), st0_u8.data_ptr(),
            v_hat_seq.data_ptr(), v_last.data_ptr(), jac_last.data_ptr(), lam_last.data_ptr(),
            mu_slots_T.data_ptr(), lam_slots_T.data_ptr(), g_bar_T.data_ptr(),
            v_prev_T.data_ptr(), jac_prev_T.data_ptr(), d_prev_st_T.data_ptr(),
            started_T_u8.data_ptr(), last_valid_t.data_ptr(), ckpt_buf.data_ptr(),
        ]
        ext.launch_kernel_raw(fns["cabinet_fwd_kernel"], stream_ptr, bh, 128, 0, i_args, f_args, p_args)

        started_T = started_T_u8.to(dtype=torch.bool)
        ctx.mark_non_differentiable(started_T)
        ctx.save_for_backward(
            v_seq_c, v0_seq_c, alpha_c, el_c, pa_c, ccb_c, pcb_c, phi_c, psi_c, beta_c,
            route_c, val_u8, torus_c, z_roots, w_roots, wq_c, wk_c, wv_c, gam_c, tq_c, eta_c,
            ckpt_buf, last_valid_t,
        )
        ctx.cfg = {
            "b": b,
            "h_cab": h_cab,
            "t_len": t_len,
            "ckpt_stride": ckpt_stride,
            "num_chunks": num_chunks,
            "n_iters": n_iters,
            "use_u1_sinks": use_u1_sinks,
            "use_mid_xattn": use_mid_xattn,
            "use_vec_riccati": use_vec_riccati,
            "use_congruent_decay": use_congruent_decay,
            "use_cayley_schur": use_cayley_schur,
            "use_josephson_snap": use_josephson_snap,
            "use_bilinear_coupling": use_bilinear_coupling,
            "control_mode": control_mode,
            "has_eta": has_eta,
            "has_beta": has_beta,
            "beta_shape": tuple(beta.shape) if beta is not None else (),
            "gamma_shape": tuple(gamma_attn.shape),
            "has_init": has_init,
            "gamma_prior": float(gamma_prior),
            "lambda_eq": float(lambda_eq),
            "damping": float(damping),
            "needs_grad": tuple(ctx.needs_input_grad),
        }
        return (
            v_hat_seq,
            v_last,
            jac_last,
            lam_last,
            mu_slots_T,
            lam_slots_T,
            g_bar_T,
            v_prev_T,
            jac_prev_T,
            d_prev_st_T,
            started_T,
        )

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[Any, ...]:
        enforce_strict_fp32()
        (
            v_seq_c, v0_seq_c, alpha_c, el_c, pa_c, ccb_c, pcb_c, phi_c, psi_c, beta_c,
            route_c, val_u8, torus_c, z_roots, w_roots, wq_c, wk_c, wv_c, gam_c, tq_c, eta_c,
            ckpt_buf, last_valid_t,
        ) = ctx.saved_tensors
        cfg = ctx.cfg
        b = cfg["b"]
        h_cab = cfg["h_cab"]
        bh = b * h_cab
        t_len = cfg["t_len"]
        ckpt_stride = cfg["ckpt_stride"]
        num_chunks = cfg["num_chunks"]
        n_iters = cfg["n_iters"]
        use_u1_sinks = cfg["use_u1_sinks"]
        use_mid_xattn = cfg["use_mid_xattn"]
        use_vec_riccati = cfg["use_vec_riccati"]
        use_congruent_decay = cfg["use_congruent_decay"]
        use_cayley_schur = cfg["use_cayley_schur"]
        use_josephson_snap = cfg["use_josephson_snap"]
        use_bilinear_coupling = cfg["use_bilinear_coupling"]
        control_mode = cfg["control_mode"]
        has_eta = cfg["has_eta"]
        has_beta = cfg["has_beta"]
        has_init = cfg["has_init"]
        dev = v_seq_c.device

        def _g(idx: int, shape: tuple[int, ...]) -> torch.Tensor:
            g = grad_outputs[idx]
            return g.contiguous() if g is not None else torch.zeros(shape, device=dev, dtype=torch.float32)

        d_v_hat_seq = _g(0, (b, h_cab, t_len, D_STATE))
        d_v_last = _g(1, (b, h_cab, D_STATE))
        d_jac_last = _g(2, (b, h_cab, D_STATE, K_STAGES))
        d_lam_last = _g(3, (b, h_cab, K_STAGES, K_STAGES))
        d_mu_slots_T = _g(4, (b, h_cab, K_CAB, K_STAGES))
        d_lam_slots_T = _g(5, (b, h_cab, K_CAB, K_STAGES, K_STAGES))
        d_g_bar_T = _g(6, (b, h_cab, K_CAB, K_STAGES))
        d_v_prev_T = _g(7, (b, h_cab, D_STATE))
        d_jac_prev_T = _g(8, (b, h_cab, D_STATE, K_STAGES))
        d_d_prev_st_T = _g(9, (b, h_cab, K_CAB))

        d_v_seq = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        d_v0_seq = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        d_alpha = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        d_el = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        d_pa = torch.empty(b, h_cab, t_len, K_STAGES, D_STATE, device=dev, dtype=torch.float32)
        d_route = torch.empty(b, h_cab, t_len, K_CAB, device=dev, dtype=torch.float32)

        empty = torch.empty(0, device=dev, dtype=torch.float32)
        d_ccb = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32) if use_u1_sinks else empty
        d_pcb = torch.empty(b, h_cab, t_len, K_STAGES, D_STATE, device=dev, dtype=torch.float32) if use_u1_sinks else empty
        d_phi = torch.empty(b, h_cab, t_len, K_STAGES, K_STAGES, device=dev, dtype=torch.float32) if use_bilinear_coupling else empty
        d_psi = torch.empty(b, h_cab, t_len, K_STAGES, K_STAGES, device=dev, dtype=torch.float32) if use_bilinear_coupling else empty
        d_beta = torch.empty(b, h_cab, t_len, device=dev, dtype=torch.float32) if has_beta else empty

        d_torus_b = torch.empty(b, h_cab, 4, 16, device=dev, dtype=torch.float32)
        d_B_schur_b = torch.empty(b, h_cab, 4, D_STATE, D_STATE, device=dev, dtype=torch.float32)
        d_wq_b = torch.empty(b, h_cab, XATTN_D, D_STATE, device=dev, dtype=torch.float32)
        d_wk_b = torch.empty(b, h_cab, XATTN_D, K_STAGES, device=dev, dtype=torch.float32)
        d_wv_b = torch.empty(b, h_cab, D_STATE, K_STAGES, device=dev, dtype=torch.float32)
        d_gamma_b = torch.empty(b, h_cab, device=dev, dtype=torch.float32)
        d_tq_b = torch.empty(b, h_cab, K_STAGES, device=dev, dtype=torch.float32)
        d_eta_b = torch.empty(b, h_cab, 4, device=dev, dtype=torch.float32)

        if has_init:
            d_mu0 = torch.empty(b, h_cab, K_CAB, K_STAGES, device=dev, dtype=torch.float32)
            d_lam0 = torch.empty(b, h_cab, K_CAB, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
            d_gb0 = torch.empty(b, h_cab, K_CAB, K_STAGES, device=dev, dtype=torch.float32)
            d_vp0 = torch.empty(b, h_cab, D_STATE, device=dev, dtype=torch.float32)
            d_jp0 = torch.empty(b, h_cab, D_STATE, K_STAGES, device=dev, dtype=torch.float32)
            d_dp0 = torch.empty(b, h_cab, K_CAB, device=dev, dtype=torch.float32)
            d_ll0 = torch.empty(b, h_cab, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
        else:
            d_mu0 = d_lam0 = d_gb0 = d_vp0 = d_jp0 = d_dp0 = d_ll0 = empty

        ext, fns = _get_kernels(dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        smem_bytes = cabinet_bwd_smem_bytes(
            ckpt_stride, n_iters, use_congruent_decay=use_congruent_decay,
            use_vec_riccati=use_vec_riccati, control_mode=control_mode,
        )
        i_args = [
            b, h_cab, t_len, ckpt_stride, num_chunks, n_iters,
            int(use_u1_sinks), int(use_mid_xattn), int(use_vec_riccati), int(use_congruent_decay),
            int(use_cayley_schur), int(use_josephson_snap), int(use_bilinear_coupling), int(control_mode),
            int(has_beta), int(has_init),
        ]
        f_args = [cfg["gamma_prior"], cfg["lambda_eq"], cfg["damping"]]
        p_args = [
            v_seq_c.data_ptr(), v0_seq_c.data_ptr(), alpha_c.data_ptr(), el_c.data_ptr(), pa_c.data_ptr(),
            ccb_c.data_ptr(), pcb_c.data_ptr(), phi_c.data_ptr(), psi_c.data_ptr(), beta_c.data_ptr(),
            route_c.data_ptr(), val_u8.data_ptr(), torus_c.data_ptr(), z_roots.data_ptr(), w_roots.data_ptr(),
            wq_c.data_ptr(), wk_c.data_ptr(), wv_c.data_ptr(), gam_c.data_ptr(), tq_c.data_ptr(), eta_c.data_ptr(),
            ckpt_buf.data_ptr(), last_valid_t.data_ptr(),
            d_v_hat_seq.data_ptr(), d_v_last.data_ptr(), d_jac_last.data_ptr(), d_lam_last.data_ptr(),
            d_mu_slots_T.data_ptr(), d_lam_slots_T.data_ptr(), d_g_bar_T.data_ptr(),
            d_v_prev_T.data_ptr(), d_jac_prev_T.data_ptr(), d_d_prev_st_T.data_ptr(),
            d_v_seq.data_ptr(), d_v0_seq.data_ptr(), d_alpha.data_ptr(), d_el.data_ptr(), d_pa.data_ptr(),
            d_ccb.data_ptr(), d_pcb.data_ptr(), d_phi.data_ptr(), d_psi.data_ptr(), d_beta.data_ptr(), d_route.data_ptr(),
            d_torus_b.data_ptr(), d_B_schur_b.data_ptr(), d_wq_b.data_ptr(), d_wk_b.data_ptr(),
            d_wv_b.data_ptr(), d_gamma_b.data_ptr(), d_tq_b.data_ptr(), d_eta_b.data_ptr(),
            d_mu0.data_ptr(), d_lam0.data_ptr(), d_gb0.data_ptr(), d_vp0.data_ptr(),
            d_jp0.data_ptr(), d_dp0.data_ptr(), d_ll0.data_ptr(),
        ]
        ext.launch_kernel_raw(fns["cabinet_bwd_kernel"], stream_ptr, bh, 128, smem_bytes, i_args, f_args, p_args)

        def _det_sum(x: torch.Tensor) -> torch.Tensor:
            return x.sum(dim=0, dtype=torch.float64).to(dtype=torch.float32)

        d_torus = _det_sum(d_torus_b)
        d_B_schur = _det_sum(d_B_schur_b)
        zf = z_roots.reshape(h_cab * 4, D_STATE, D_STATE)
        dbf = d_B_schur.reshape(h_cab * 4, D_STATE, D_STATE)
        d_g_roots = torch.bmm(torch.bmm(zf, dbf), zf.transpose(-1, -2)).reshape(h_cab, 4, D_STATE, D_STATE)
        d_wq = _det_sum(d_wq_b)
        d_wk = _det_sum(d_wk_b)
        d_wv = _det_sum(d_wv_b)
        d_gamma = _det_sum(d_gamma_b).view(cfg["gamma_shape"])
        d_tq = _det_sum(d_tq_b)
        d_eta = _det_sum(d_eta_b)

        needs = cfg["needs_grad"]
        d_beta_out = d_beta.view(cfg["beta_shape"]) if (has_beta and needs[19]) else None
        return (
            d_v_seq if needs[0] else None,
            d_v0_seq if needs[1] else None,
            d_alpha if needs[2] else None,
            d_el if needs[3] else None,
            d_pa if needs[4] else None,
            d_route if needs[5] else None,
            None,  # valid_blk
            d_torus if needs[7] else None,
            d_g_roots if needs[8] else None,
            d_wq if needs[9] else None,
            d_wk if needs[10] else None,
            d_wv if needs[11] else None,
            d_gamma if needs[12] else None,
            d_tq if needs[13] else None,
            d_eta if (has_eta and needs[14]) else None,
            d_ccb if (use_u1_sinks and needs[15]) else None,
            d_pcb if (use_u1_sinks and needs[16]) else None,
            d_phi if (use_bilinear_coupling and needs[17]) else None,
            d_psi if (use_bilinear_coupling and needs[18]) else None,
            d_beta_out,
            d_mu0 if (has_init and needs[20]) else None,
            d_lam0 if (has_init and needs[21]) else None,
            d_gb0 if (has_init and needs[22]) else None,
            d_vp0 if (has_init and needs[23]) else None,
            d_jp0 if (has_init and needs[24]) else None,
            d_dp0 if (has_init and needs[25]) else None,
            d_ll0 if (has_init and needs[26]) else None,
            None,  # started_0
            None, None, None, None, None, None, None, None, None, None, None, None, None, None,
        )


def persistent_cabinet_snap_autograd(
    v_seq: torch.Tensor,
    v0_seq: torch.Tensor,
    alpha: torch.Tensor,
    erase_logit: torch.Tensor,
    p_anc: torch.Tensor,
    route_st: torch.Tensor,
    valid_blk: torch.Tensor,
    torus_theta: torch.Tensor,
    g_roots: torch.Tensor,
    w_xattn_q: torch.Tensor,
    w_xattn_k: torch.Tensor,
    w_xattn_v: torch.Tensor,
    gamma_attn: torch.Tensor,
    theta_q: torch.Tensor,
    eta_crys: torch.Tensor | None = None,
    c_cb: torch.Tensor | None = None,
    p_cb: torch.Tensor | None = None,
    phi: torch.Tensor | None = None,
    psi: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    init_state: tuple[torch.Tensor, ...] | None = None,
    use_u1_sinks: bool = True,
    use_mid_xattn: bool = True,
    use_vec_riccati: bool = True,
    use_congruent_decay: bool = True,
    use_cayley_schur: bool = True,
    use_josephson_snap: bool = True,
    use_bilinear_coupling: bool = False,
    control_mode: bool = False,
    n_iters: int = 1,
    gamma_prior: float = 0.3,
    lambda_eq: float = 0.30,
    damping: float = 0.02,
    ckpt_stride: int = 16,
) -> tuple[torch.Tensor, ...]:
    """Clean Python wrapper for PersistentCabinetSnapAutograd (supports 3D H=1 or 4D H>=1)."""
    unheaded = v_seq.dim() == 3
    if unheaded:
        v_seq = v_seq.unsqueeze(1)
        v0_seq = v0_seq.unsqueeze(1)
        alpha = alpha.unsqueeze(1)
        erase_logit = erase_logit.unsqueeze(1)
        p_anc = p_anc.unsqueeze(1)
        route_st = route_st.unsqueeze(1)
        torus_theta = torus_theta.unsqueeze(0)
        g_roots = g_roots.unsqueeze(0)
        w_xattn_q = w_xattn_q.unsqueeze(0)
        w_xattn_k = w_xattn_k.unsqueeze(0)
        w_xattn_v = w_xattn_v.unsqueeze(0)
        gamma_attn = gamma_attn.reshape(1)
        theta_q = theta_q.unsqueeze(0)
        if eta_crys is not None:
            eta_crys = eta_crys.unsqueeze(0)
        if c_cb is not None:
            c_cb = c_cb.unsqueeze(1)
        if p_cb is not None:
            p_cb = p_cb.unsqueeze(1)
        if phi is not None:
            phi = phi.unsqueeze(1)
        if psi is not None:
            psi = psi.unsqueeze(1)
        if beta is not None:
            beta = beta.unsqueeze(1)
        if init_state is not None:
            init_state = tuple(x.unsqueeze(1) for x in init_state)

    if init_state is not None:
        mu0, lam0, gb0, vp0, jp0, dp0, ll0, st0 = init_state
    else:
        mu0 = lam0 = gb0 = vp0 = jp0 = dp0 = ll0 = st0 = None

    outs = PersistentCabinetSnapAutograd.apply(
        v_seq, v0_seq, alpha, erase_logit, p_anc, route_st, valid_blk,
        torus_theta, g_roots, w_xattn_q, w_xattn_k, w_xattn_v, gamma_attn, theta_q, eta_crys,
        c_cb, p_cb, phi, psi, beta,
        mu0, lam0, gb0, vp0, jp0, dp0, ll0, st0,
        bool(use_u1_sinks), bool(use_mid_xattn), bool(use_vec_riccati), bool(use_congruent_decay),
        bool(use_cayley_schur), bool(use_josephson_snap), bool(use_bilinear_coupling), bool(control_mode),
        int(n_iters), float(gamma_prior), float(lambda_eq), float(damping), int(ckpt_stride),
        bool(torch.is_grad_enabled()),
    )
    if unheaded:
        return tuple(x.squeeze(1) for x in outs)
    return outs


# ==============================================================================
# Op 2: HybridKVRingSnapAutograd
# ==============================================================================


class HybridKVRingSnapAutograd(torch.autograd.Function):
    """Segment-checkpointed multi-head IEEE FP32 HybridKV Ring Tape op."""

    @staticmethod
    def forward(
        ctx: Any,
        q_all: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        g_all: torch.Tensor,
        valid_blk: torch.Tensor,
        k_tape_0: torch.Tensor,
        v_tape_0: torch.Tensor,
        filled_0: torch.Tensor,
        ptr_0: torch.Tensor,
        ckpt_stride: int,
        allow_ckpt: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        enforce_strict_fp32()
        assert ckpt_stride in (8, 16, 32), f"ckpt_stride must be 8, 16, or 32; got {ckpt_stride}"
        assert q_all.dim() == 4, f"Expected [B, H, T, 32], got {tuple(q_all.shape)}"
        b, h_cab, t_len, d_kv = q_all.shape
        bh = b * h_cab
        m_kv = k_tape_0.shape[2]
        assert d_kv == D_KV and m_kv <= MAX_M_KV
        dev = q_all.device
        num_chunks = max(1, (t_len + ckpt_stride - 1) // ckpt_stride)

        q_c = q_all.contiguous()
        k_c = k_all.contiguous()
        v_c = v_all.contiguous()
        g_c = g_all.reshape(b, h_cab, t_len).contiguous()
        val_u8 = valid_blk.to(dtype=torch.uint8).contiguous()
        kt0_c = k_tape_0.contiguous()
        vt0_c = v_tape_0.contiguous()
        f0_c = filled_0.contiguous()
        p0_c = ptr_0.contiguous()

        out_seq = torch.empty(b, h_cab, t_len, D_KV, device=dev, dtype=torch.float32)
        kt_T = torch.empty(b, h_cab, m_kv, D_KV, device=dev, dtype=torch.float32)
        vt_T = torch.empty(b, h_cab, m_kv, D_KV, device=dev, dtype=torch.float32)
        f_T = torch.empty(b, h_cab, m_kv, device=dev, dtype=torch.float32)
        p_T = torch.empty(b, h_cab, m_kv, device=dev, dtype=torch.float32)
        save_ckpt = 1 if (allow_ckpt and any(ctx.needs_input_grad)) else 0
        if save_ckpt:
            ckpt_buf = torch.empty((bh, num_chunks, 1056), device=dev, dtype=torch.float32)
        else:
            ckpt_buf = torch.empty(1, device=dev, dtype=torch.float32)

        ext, fns = _get_kernels(dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        i_args = [b, h_cab, t_len, m_kv, ckpt_stride, num_chunks, int(save_ckpt)]
        p_args = [
            q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(), g_c.data_ptr(), val_u8.data_ptr(),
            kt0_c.data_ptr(), vt0_c.data_ptr(), f0_c.data_ptr(), p0_c.data_ptr(),
            out_seq.data_ptr(), kt_T.data_ptr(), vt_T.data_ptr(), f_T.data_ptr(), p_T.data_ptr(),
            ckpt_buf.data_ptr(),
        ]
        ext.launch_kernel_raw(fns["kv_ring_fwd_kernel"], stream_ptr, bh, 32, 0, i_args, [], p_args)

        ctx.save_for_backward(q_c, k_c, v_c, g_c, val_u8, ckpt_buf)
        ctx.cfg = {
            "b": b,
            "h_cab": h_cab,
            "t_len": t_len,
            "m_kv": m_kv,
            "ckpt_stride": ckpt_stride,
            "num_chunks": num_chunks,
            "g_shape": tuple(g_all.shape),
            "needs": tuple(ctx.needs_input_grad),
        }
        return out_seq, kt_T, vt_T, f_T, p_T

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[Any, ...]:
        enforce_strict_fp32()
        q_c, k_c, v_c, g_c, val_u8, ckpt_buf = ctx.saved_tensors
        cfg = ctx.cfg
        b = cfg["b"]
        h_cab = cfg["h_cab"]
        bh = b * h_cab
        t_len = cfg["t_len"]
        m_kv = cfg["m_kv"]
        ckpt_stride = cfg["ckpt_stride"]
        num_chunks = cfg["num_chunks"]
        dev = q_c.device

        def _g(idx: int, shape: tuple[int, ...]) -> torch.Tensor:
            g = grad_outputs[idx]
            return g.contiguous() if g is not None else torch.zeros(shape, device=dev, dtype=torch.float32)

        d_out = _g(0, (b, h_cab, t_len, D_KV))
        d_kt_T = _g(1, (b, h_cab, m_kv, D_KV))
        d_vt_T = _g(2, (b, h_cab, m_kv, D_KV))
        d_f_T = _g(3, (b, h_cab, m_kv))
        d_p_T = _g(4, (b, h_cab, m_kv))

        d_q = torch.empty(b, h_cab, t_len, D_KV, device=dev, dtype=torch.float32)
        d_k = torch.empty(b, h_cab, t_len, D_KV, device=dev, dtype=torch.float32)
        d_v = torch.empty(b, h_cab, t_len, D_KV, device=dev, dtype=torch.float32)
        d_g = torch.empty(b, h_cab, t_len, device=dev, dtype=torch.float32)
        d_kt0 = torch.empty(b, h_cab, m_kv, D_KV, device=dev, dtype=torch.float32)
        d_vt0 = torch.empty(b, h_cab, m_kv, D_KV, device=dev, dtype=torch.float32)
        d_f0 = torch.empty(b, h_cab, m_kv, device=dev, dtype=torch.float32)
        d_p0 = torch.empty(b, h_cab, m_kv, device=dev, dtype=torch.float32)

        ext, fns = _get_kernels(dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        smem_bytes = kv_bwd_smem_bytes(ckpt_stride)
        i_args = [b, h_cab, t_len, m_kv, ckpt_stride, num_chunks]
        p_args = [
            q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(), g_c.data_ptr(), val_u8.data_ptr(),
            ckpt_buf.data_ptr(),
            d_out.data_ptr(), d_kt_T.data_ptr(), d_vt_T.data_ptr(), d_f_T.data_ptr(), d_p_T.data_ptr(),
            d_q.data_ptr(), d_k.data_ptr(), d_v.data_ptr(), d_g.data_ptr(),
            d_kt0.data_ptr(), d_vt0.data_ptr(), d_f0.data_ptr(), d_p0.data_ptr(),
        ]
        ext.launch_kernel_raw(fns["kv_ring_bwd_kernel"], stream_ptr, bh, 32, smem_bytes, i_args, [], p_args)

        needs = cfg["needs"]
        return (
            d_q if needs[0] else None,
            d_k if needs[1] else None,
            d_v if needs[2] else None,
            d_g.view(cfg["g_shape"]) if needs[3] else None,
            None,
            d_kt0 if needs[5] else None,
            d_vt0 if needs[6] else None,
            d_f0 if needs[7] else None,
            d_p0 if needs[8] else None,
            None,
            None,
        )


def hybrid_kv_ring_snap_autograd(
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    g_all: torch.Tensor,
    valid_blk: torch.Tensor,
    k_tape_0: torch.Tensor,
    v_tape_0: torch.Tensor,
    filled_0: torch.Tensor,
    ptr_0: torch.Tensor,
    ckpt_stride: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clean Python wrapper for HybridKVRingSnapAutograd (supports 3D H=1 or 4D H>=1)."""
    unheaded = q_all.dim() == 3
    if unheaded:
        q_all = q_all.unsqueeze(1)
        k_all = k_all.unsqueeze(1)
        v_all = v_all.unsqueeze(1)
        g_all = g_all.unsqueeze(1)
        k_tape_0 = k_tape_0.unsqueeze(1)
        v_tape_0 = v_tape_0.unsqueeze(1)
        filled_0 = filled_0.unsqueeze(1)
        ptr_0 = ptr_0.unsqueeze(1)
    outs = HybridKVRingSnapAutograd.apply(
        q_all, k_all, v_all, g_all, valid_blk, k_tape_0, v_tape_0, filled_0, ptr_0, int(ckpt_stride),
        bool(torch.is_grad_enabled()),
    )
    if unheaded:
        return tuple(x.squeeze(1) for x in outs)
    return outs


# ==============================================================================
# Verification Suite
# ==============================================================================


def _grad_metrics(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float, float, float]:
    """Return (max_abs_diff, rel_norm_err, cosine_sim, ref_norm)."""
    r = ref.detach().double().reshape(-1)
    g = got.detach().double().reshape(-1)
    diff = r - g
    max_abs = float(diff.abs().max().item()) if r.numel() else 0.0
    rn = float(r.norm().item())
    gn = float(g.norm().item())
    dn = float(diff.norm().item())
    rel_norm = dn / max(rn, 1e-6)
    if rn < 1e-12 and gn < 1e-12:
        cos = 1.0
    else:
        cos = float(F.cosine_similarity(r.unsqueeze(0), g.unsqueeze(0), dim=-1, eps=1e-12).item())
    return max_abs, rel_norm, cos, rn


def _make_inputs(
    b: int,
    h_cab: int | None,
    t_len: int,
    dev: torch.device,
    gen: torch.Generator,
    use_u1: bool,
    use_bi: bool,
    use_beta: bool,
    use_init: bool,
    use_eta: bool,
) -> dict[str, Any]:
    unheaded = h_cab is None
    h = 1 if unheaded else h_cab
    shape_bt = (b, t_len) if unheaded else (b, h, t_len)
    shape_h = () if unheaded else (h,)

    def _r(*sz: int, scale: float = 1.0) -> torch.Tensor:
        return (scale * torch.randn(*sz, generator=gen)).to(dev).requires_grad_(True)

    v_seq = _r(*shape_bt, 32, scale=0.3)
    v0_seq = _r(*shape_bt, 32, scale=0.3)
    alpha = torch.sigmoid(torch.randn(*shape_bt, 8, generator=gen)).to(dev).requires_grad_(True)
    el = (-1.0 + 0.5 * torch.randn(*shape_bt, 8, generator=gen)).to(dev).requires_grad_(True)
    pa = _r(*shape_bt, 8, 32, scale=0.2)
    route_st = torch.softmax(torch.randn(*shape_bt, 8, generator=gen), dim=-1).to(dev).requires_grad_(True)

    valid_blk = (torch.rand(b, t_len, generator=gen) > 0.12).to(dev)
    valid_blk[:, 0] = False
    valid_blk[:, -1] = False
    if t_len > 2:
        valid_blk[:, 2] = True

    torus = _r(*shape_h, 4, 16, scale=0.4)
    rs = (0.2 * torch.randn(*shape_h, 4, 32, 32, generator=gen)).to(dev)
    g_roots = (rs - rs.transpose(-1, -2)).detach().requires_grad_(True)
    wq = _r(*shape_h, 16, 32, scale=0.15)
    wk = _r(*shape_h, 16, 8, scale=0.15)
    wv = _r(*shape_h, 32, 8, scale=0.15)
    gam = (torch.full((1,), 0.12, device=dev).squeeze(0) if unheaded else (0.12 + 0.03 * torch.randn(h, generator=gen)).to(dev)).requires_grad_(True)
    tq = (-0.5 + 0.4 * torch.randn(*shape_h, 8, generator=gen)).to(dev).requires_grad_(True)
    eta = (0.3 * torch.randn(*shape_h, 4, generator=gen)).to(dev).requires_grad_(True) if use_eta else None

    ccb = (-0.5 + 0.2 * torch.randn(*shape_bt, 8, generator=gen)).to(dev).requires_grad_(True) if use_u1 else None
    pcb = _r(*shape_bt, 8, 32, scale=0.2) if use_u1 else None
    phi = (torch.diag_embed(alpha.detach().cpu()) + 0.08 * torch.randn(*shape_bt, 8, 8, generator=gen)).to(dev).requires_grad_(True) if use_bi else None
    psi = _r(*shape_bt, 8, 8, scale=0.08) if use_bi else None
    beta = torch.sigmoid(torch.randn(*shape_bt, 1, generator=gen)).to(dev).requires_grad_(True) if use_beta else None

    init_state = None
    if use_init:
        sh_b = (b,) if unheaded else (b, h)
        mu0 = _r(*sh_b, 8, 8, scale=0.2)
        lm = 0.2 * torch.randn(*sh_b, 8, 8, 8, generator=gen)
        lam0 = (lm @ lm.transpose(-1, -2) + 0.35 * torch.eye(8)).to(dev).requires_grad_(True)
        gb0 = _r(*sh_b, 8, 8, scale=0.1)
        vp0 = _r(*sh_b, 32, scale=0.2)
        jp0 = _r(*sh_b, 32, 8, scale=0.15)
        dp0 = torch.softmax(torch.randn(*sh_b, 8, generator=gen), dim=-1).to(dev).requires_grad_(True)
        ll0 = (lam0[..., 0, :, :].detach().clone()).requires_grad_(True)
        st0 = (torch.rand(*sh_b, generator=gen) > 0.4).to(dev)
        init_state = (mu0, lam0, gb0, vp0, jp0, dp0, ll0, st0)

    return dict(
        v_seq=v_seq, v0_seq=v0_seq, alpha=alpha, erase_logit=el, p_anc=pa, route_st=route_st, valid_blk=valid_blk,
        torus_theta=torus, g_roots=g_roots, w_xattn_q=wq, w_xattn_k=wk, w_xattn_v=wv, gamma_attn=gam, theta_q=tq,
        eta_crys=eta, c_cb=ccb, p_cb=pcb, phi=phi, psi=psi, beta=beta, init_state=init_state,
    )


def _run_e2e_and_smem_tests(dev: torch.device) -> dict[str, Any]:
    g_cpu = torch.Generator(device="cpu").manual_seed(20951)
    report: dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(dev),
        "capability": list(torch.cuda.get_device_capability(dev)),
        "smem_budget": {},
        "cabinet_parity": [],
        "kv_ring_parity": [],
        "stride_and_repeat": {},
        "no_grad_vram": {},
        "speed_benchmarks": {},
    }

    print("=== 1. Shared Memory Budget Verification ===")
    for nm, cfg_s in [
        ("J2_J3_C16_n1", dict(ckpt_stride=16, n_iters=1, use_congruent_decay=True, use_vec_riccati=True, control_mode=False)),
        ("J1_C16_n1", dict(ckpt_stride=16, n_iters=1, use_congruent_decay=False, use_vec_riccati=True, control_mode=False)),
        ("J1_C16_n3", dict(ckpt_stride=16, n_iters=3, use_congruent_decay=False, use_vec_riccati=True, control_mode=False)),
        ("J3_C8_n1", dict(ckpt_stride=8, n_iters=1, use_congruent_decay=True, use_vec_riccati=True, control_mode=False)),
        ("J3_C32_n1", dict(ckpt_stride=32, n_iters=1, use_congruent_decay=True, use_vec_riccati=True, control_mode=False)),
        ("J1_C32_n3", dict(ckpt_stride=32, n_iters=3, use_congruent_decay=False, use_vec_riccati=True, control_mode=False)),
    ]:
        sb = cabinet_bwd_smem_bytes(**cfg_s)
        report["smem_budget"][nm] = sb
        print(f"  [{nm:14s}] bwd_smem_bytes = {sb} B ({sb / 1024.0:.2f} KB)")
        if cfg_s["ckpt_stride"] == 16 and cfg_s["n_iters"] == 1:
            assert sb <= 32768, f"{nm} exceeded 32 KB: {sb}"
        assert sb <= 65536, f"{nm} exceeded 64 KB: {sb}"

    print("=== 2. Cabinet Snap Multi-Head & Mode Parity (J1, J2, J3, Control, Bilinear) ===")
    modes = [
        ("J1", dict(use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_congruent_decay=False, use_cayley_schur=False, use_josephson_snap=False, use_bilinear_coupling=False, control_mode=False, use_beta=False, n_iters=3)),
        ("J2", dict(use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_congruent_decay=True, use_cayley_schur=True, use_josephson_snap=False, use_bilinear_coupling=True, control_mode=False, use_beta=True, n_iters=1)),
        ("J3", dict(use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_congruent_decay=True, use_cayley_schur=True, use_josephson_snap=True, use_bilinear_coupling=True, control_mode=False, use_beta=True, n_iters=1)),
        ("J3_n3", dict(use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_congruent_decay=True, use_cayley_schur=True, use_josephson_snap=True, use_bilinear_coupling=True, control_mode=False, use_beta=True, n_iters=3)),
        ("IMM-Control", dict(use_u1_sinks=False, use_mid_xattn=False, use_vec_riccati=False, use_congruent_decay=False, use_cayley_schur=False, use_josephson_snap=False, use_bilinear_coupling=False, control_mode=True, use_beta=False, n_iters=1)),
    ]

    test_cases: list[tuple[str, int | None, int, int, bool]] = []
    # 3D unheaded + 4D multi-head across T in {16, 64, 256} and H_cab in {1, 2, 4, 8}
    for t_len in (16, 64, 256):
        for m_name, _ in modes:
            if t_len == 256 and m_name in ("J1", "J3_n3"):
                continue
            h_spec: int | None = None if t_len == 16 and m_name == "J3" else (4 if m_name in ("J2", "J3") else 2)
            use_init = (t_len == 64)
            test_cases.append((m_name, h_spec, t_len, 16, use_init))
    for h_spec in (1, 2, 4, 8):
        test_cases.append(("J3", h_spec, 64, 16, True))
    for c_st in (8, 32):
        test_cases.append(("J3", 4, 64, c_st, True))
        test_cases.append(("J1", 2, 32, c_st, True))

    mode_map = dict(modes)
    for m_name, h_spec, t_len, c_st, use_init in test_cases:
        mc = mode_map[m_name]
        b = 2 if (h_spec is not None and h_spec >= 4) else 3
        inp = _make_inputs(
            b, h_spec, t_len, dev, g_cpu,
            use_u1=mc["use_u1_sinks"], use_bi=mc["use_bilinear_coupling"],
            use_beta=mc["use_beta"], use_init=use_init, use_eta=mc["use_josephson_snap"],
        )
        kw = dict(
            use_u1_sinks=mc["use_u1_sinks"],
            use_mid_xattn=mc["use_mid_xattn"],
            use_vec_riccati=mc["use_vec_riccati"],
            use_congruent_decay=mc["use_congruent_decay"],
            use_cayley_schur=mc["use_cayley_schur"],
            use_josephson_snap=mc["use_josephson_snap"],
            use_bilinear_coupling=mc["use_bilinear_coupling"],
            control_mode=mc["control_mode"],
            n_iters=mc["n_iters"],
        )
        out_ref = reference_cabinet_snap_rollout(**inp, **kw)
        out_cu = persistent_cabinet_snap_autograd(**inp, **kw, ckpt_stride=c_st)
        fwd_diff = max((r.float() - g.float()).abs().max().item() for r, g in zip(out_ref[:10], out_cu[:10]))
        assert all(torch.isfinite(x).all() for x in out_cu[:10])

        weights = [torch.randn_like(o) * 0.2 for o in out_ref[:10]]
        loss_ref = sum((o * w).sum() for o, w in zip(out_ref[:10], weights))
        loss_cu = sum((o * w).sum() for o, w in zip(out_cu[:10], weights))

        diff_inputs = [inp["v_seq"], inp["v0_seq"], inp["erase_logit"], inp["p_anc"], inp["route_st"], inp["torus_theta"], inp["g_roots"]]
        names = ["v_seq", "v0_seq", "el", "pa", "route_st", "torus", "g_roots"]
        if not mc["use_bilinear_coupling"]:
            diff_inputs.append(inp["alpha"]); names.append("alpha")
        if mc["use_u1_sinks"]:
            diff_inputs += [inp["c_cb"], inp["p_cb"]]; names += ["c_cb", "p_cb"]
        if mc["use_bilinear_coupling"]:
            diff_inputs += [inp["phi"], inp["psi"]]; names += ["phi", "psi"]
        if mc["use_beta"]:
            diff_inputs.append(inp["beta"]); names.append("beta")
        if mc["use_mid_xattn"]:
            diff_inputs += [inp["w_xattn_q"], inp["w_xattn_k"], inp["w_xattn_v"], inp["gamma_attn"]]
            names += ["wq", "wk", "wv", "gamma_attn"]
        if (mc["use_congruent_decay"] or mc["use_vec_riccati"]) and not mc["control_mode"]:
            diff_inputs.append(inp["theta_q"]); names.append("theta_q")
        if mc["use_josephson_snap"]:
            diff_inputs.append(inp["eta_crys"]); names.append("eta_crys")
        if inp["init_state"] is not None:
            mu0, lam0, gb0, vp0, jp0, dp0, ll0, _ = inp["init_state"]
            diff_inputs += [mu0, lam0, vp0, jp0, dp0]
            names += ["mu0", "lam0", "vp0", "jp0", "dp0"]
            if mc["control_mode"]:
                diff_inputs.append(gb0); names.append("gb0")

        gr_ref = torch.autograd.grad(loss_ref, diff_inputs, allow_unused=True)
        gr_cu = torch.autograd.grad(loss_cu, diff_inputs, allow_unused=True)
        worst_rel = 0.0
        worst_cos = 1.0
        worst_nm = ""
        for nm, r_t, g_t in zip(names, gr_ref, gr_cu):
            assert r_t is not None and g_t is not None, f"Missing grad for {nm} ({m_name})"
            abs_d, rel_n, cos, rn = _grad_metrics(r_t, g_t)
            if rn >= 1e-3:
                if rel_n > worst_rel:
                    worst_rel = rel_n
                    worst_nm = nm
            else:
                assert abs_d <= 1e-6, f"Near-zero grad diff {abs_d} for {nm}"
            worst_cos = min(worst_cos, cos)

        h_lbl = "3D" if h_spec is None else f"H{h_spec}"
        print(f"  [{m_name:11s} {h_lbl:2s} T={t_len:3d} C={c_st:2d} init={int(use_init)}] "
              f"fwd_diff={fwd_diff:.2e} max_rel={worst_rel:.2e} ({worst_nm}) min_cos={worst_cos:.7f}")
        assert fwd_diff <= 1e-5, f"fwd_diff={fwd_diff}"
        assert worst_rel <= 5e-5, f"worst_rel={worst_rel} ({worst_nm})"
        assert worst_cos >= 0.99999, f"worst_cos={worst_cos}"
        report["cabinet_parity"].append({
            "mode": m_name,
            "H_cab": h_lbl,
            "T": t_len,
            "C": c_st,
            "init": use_init,
            "fwd_diff": fwd_diff,
            "max_rel_grad": worst_rel,
            "worst_param": worst_nm,
            "min_cos": worst_cos,
        })

    print("=== 3. Multi-Head HybridKVRingSnap Parity (H_cab in {3D, 1, 2, 4, 8}) ===")
    for h_spec in (None, 1, 2, 4, 8):
        b_kv, t_kv, m_kv = 3, 48, 16
        sh_kv = (b_kv,) if h_spec is None else (b_kv, h_spec)
        qk = torch.randn(*sh_kv, t_kv, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        kk = torch.randn(*sh_kv, t_kv, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        vk = torch.randn(*sh_kv, t_kv, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        gk = torch.sigmoid(torch.randn(*sh_kv, t_kv, 1, generator=g_cpu)).to(dev).requires_grad_(True)
        val_kv = (torch.rand(b_kv, t_kv, generator=g_cpu) > 0.15).to(dev)
        kt0 = torch.randn(*sh_kv, m_kv, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        vt0 = torch.randn(*sh_kv, m_kv, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        f0 = (0.1 + 0.9 * torch.rand(*sh_kv, m_kv, generator=g_cpu)).to(dev).requires_grad_(True)
        p0 = torch.softmax(torch.randn(*sh_kv, m_kv, generator=g_cpu), dim=-1).to(dev).requires_grad_(True)

        outs_ref = reference_kv_ring_snap(qk, kk, vk, gk, val_kv, kt0, vt0, f0, p0)
        outs_cu = hybrid_kv_ring_snap_autograd(qk, kk, vk, gk, val_kv, kt0, vt0, f0, p0, ckpt_stride=16)
        fwd_diff = max((r - g).abs().max().item() for r, g in zip(outs_ref, outs_cu))
        ws = [torch.randn_like(o) for o in outs_ref]
        kv_inps = (qk, kk, vk, gk, kt0, vt0, f0, p0)
        gr_ref = torch.autograd.grad(sum((o * w).sum() for o, w in zip(outs_ref, ws)), kv_inps)
        gr_cu = torch.autograd.grad(sum((o * w).sum() for o, w in zip(outs_cu, ws)), kv_inps)
        worst_rel = max(_grad_metrics(r, g)[1] for r, g in zip(gr_ref, gr_cu))
        min_cos = min(_grad_metrics(r, g)[2] for r, g in zip(gr_ref, gr_cu))
        h_lbl = "3D" if h_spec is None else f"H{h_spec}"
        print(f"  [kv_ring_snap {h_lbl:2s}] fwd_diff={fwd_diff:.2e} max_rel={worst_rel:.2e} min_cos={min_cos:.7f}")
        assert fwd_diff <= 1e-5 and worst_rel <= 5e-5 and min_cos >= 0.99999
        report["kv_ring_parity"].append({"H_cab": h_lbl, "fwd_diff": fwd_diff, "max_rel_grad": worst_rel, "min_cos": min_cos})

    print("=== 4. Repeat Backward Bit-Identity & Stride C in {8, 16, 32} (J3, H=4, T=128) ===")
    b_r, h_r, t_r = 4, 4, 128
    inp_r = _make_inputs(b_r, h_r, t_r, dev, g_cpu, use_u1=True, use_bi=True, use_beta=True, use_init=True, use_eta=True)
    mu0, lam0, gb0, vp0, jp0, dp0, ll0, _ = inp_r["init_state"]
    inps_r = (
        inp_r["v_seq"], inp_r["v0_seq"], inp_r["erase_logit"], inp_r["p_anc"], inp_r["route_st"],
        inp_r["torus_theta"], inp_r["g_roots"], inp_r["w_xattn_q"], inp_r["w_xattn_k"], inp_r["w_xattn_v"],
        inp_r["gamma_attn"], inp_r["theta_q"], inp_r["eta_crys"], inp_r["c_cb"], inp_r["p_cb"],
        inp_r["phi"], inp_r["psi"], inp_r["beta"], mu0, lam0, vp0, jp0, dp0,
    )
    kw_r = dict(
        use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_congruent_decay=True,
        use_cayley_schur=True, use_josephson_snap=True, use_bilinear_coupling=True, control_mode=False, n_iters=1,
    )
    o1 = persistent_cabinet_snap_autograd(**inp_r, **kw_r, ckpt_stride=16)
    wl = torch.randn_like(o1[0])
    g1 = torch.autograd.grad((o1[0] * wl).sum(), inps_r, retain_graph=True)
    g2 = torch.autograd.grad((o1[0] * wl).sum(), inps_r)
    rep_diff = max((a - b_g).abs().max().item() for a, b_g in zip(g1, g2))
    assert rep_diff == 0.0, f"repeat_diff={rep_diff}"

    stride_outs: dict[int, torch.Tensor] = {}
    stride_grads: dict[int, tuple[torch.Tensor, ...]] = {}
    stride_vram: dict[int, int] = {}
    for c_st in (8, 16, 32):
        torch.cuda.synchronize(dev)
        base_m = torch.cuda.memory_allocated(dev)
        oc = persistent_cabinet_snap_autograd(**inp_r, **kw_r, ckpt_stride=c_st)
        act_b = torch.cuda.memory_allocated(dev) - base_m
        stride_outs[c_st] = oc[0].detach()
        stride_grads[c_st] = torch.autograd.grad((oc[0] * wl).sum(), inps_r)
        stride_vram[c_st] = int(act_b)
    fd_str = max((stride_outs[16] - stride_outs[c_st]).abs().max().item() for c_st in (8, 32))
    gd_str = max(max((a - b_g).abs().max().item() for a, b_g in zip(stride_grads[16], stride_grads[c_st])) for c_st in (8, 32))
    assert fd_str == 0.0 and gd_str <= 1e-6
    assert stride_vram[8] > stride_vram[16] > stride_vram[32]
    print(f"  repeat_diff={rep_diff:.1e} | stride_fwd_diff={fd_str:.1e} stride_bwd_diff={gd_str:.1e} | "
          f"act_bytes={stride_vram[8]}/{stride_vram[16]}/{stride_vram[32]}")
    report["stride_and_repeat"] = {
        "repeat_diff": rep_diff,
        "stride_fwd_diff": fd_str,
        "stride_bwd_diff": gd_str,
        "act_bytes": stride_vram,
    }

    print("=== 5. torch.no_grad() 4 B ckpt_buf Check (B=8, H=4, T=2048, C=8 vs C=32) ===")
    b_ng, h_ng, t_ng = 8, 4, 2048
    ng_peak: dict[str, int] = {}
    with torch.no_grad():
        inp_ng = _make_inputs(b_ng, h_ng, t_ng, dev, g_cpu, use_u1=True, use_bi=True, use_beta=True, use_init=False, use_eta=True)
        _ = persistent_cabinet_snap_autograd(**inp_ng, **kw_r, ckpt_stride=8)
        torch.cuda.synchronize(dev)
        for c_st in (8, 32):
            torch.cuda.reset_peak_memory_stats(dev)
            base_ng = torch.cuda.memory_allocated(dev)
            o_ng = persistent_cabinet_snap_autograd(**inp_ng, **kw_r, ckpt_stride=c_st)
            torch.cuda.synchronize(dev)
            ng_peak[f"cab_C{c_st}"] = int(torch.cuda.max_memory_allocated(dev) - base_ng)
            del o_ng

        qk_ng = torch.randn(b_ng, h_ng, t_ng, D_KV, device=dev)
        kk_ng = torch.randn(b_ng, h_ng, t_ng, D_KV, device=dev)
        vk_ng = torch.randn(b_ng, h_ng, t_ng, D_KV, device=dev)
        gk_ng = torch.sigmoid(torch.randn(b_ng, h_ng, t_ng, 1, device=dev))
        vb_ng = torch.ones(b_ng, t_ng, dtype=torch.bool, device=dev)
        kt0_ng = torch.zeros(b_ng, h_ng, MAX_M_KV, D_KV, device=dev)
        vt0_ng = torch.zeros(b_ng, h_ng, MAX_M_KV, D_KV, device=dev)
        f0_ng = torch.zeros(b_ng, h_ng, MAX_M_KV, device=dev)
        p0_ng = torch.cat([torch.ones(b_ng, h_ng, 1, device=dev), torch.zeros(b_ng, h_ng, MAX_M_KV - 1, device=dev)], dim=-1)
        _ = hybrid_kv_ring_snap_autograd(qk_ng, kk_ng, vk_ng, gk_ng, vb_ng, kt0_ng, vt0_ng, f0_ng, p0_ng, ckpt_stride=8)
        torch.cuda.synchronize(dev)
        for c_st in (8, 32):
            torch.cuda.reset_peak_memory_stats(dev)
            base_ng = torch.cuda.memory_allocated(dev)
            o_kv = hybrid_kv_ring_snap_autograd(qk_ng, kk_ng, vk_ng, gk_ng, vb_ng, kt0_ng, vt0_ng, f0_ng, p0_ng, ckpt_stride=c_st)
            torch.cuda.synchronize(dev)
            ng_peak[f"kv_C{c_st}"] = int(torch.cuda.max_memory_allocated(dev) - base_ng)
            del o_kv
    cab_delta = ng_peak["cab_C8"] - ng_peak["cab_C32"]
    kv_delta = ng_peak["kv_C8"] - ng_peak["kv_C32"]
    assert cab_delta == 0 and kv_delta == 0
    print(f"  no_grad C8-C32 VRAM delta: Cabinet={cab_delta} B, HybridKV={kv_delta} B")
    report["no_grad_vram"] = {"cab_delta": cab_delta, "kv_delta": kv_delta, "peaks": ng_peak}

    print("=== 6. Fwd+Bwd Wall-Clock Benchmark (J3 vs J1 vs v1.20, B=16, H=1, T=512) ===")
    b_sp, t_sp = 16, 512
    inp_sp = _make_inputs(b_sp, None, t_sp, dev, g_cpu, use_u1=True, use_bi=True, use_beta=True, use_init=False, use_eta=True)
    inp_v120 = {k: v for k, v in inp_sp.items() if k != "eta_crys"}

    def _bench(fn) -> float:
        fn()
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(5):
            fn()
        torch.cuda.synchronize(dev)
        return (time.perf_counter() - t0) * 1000.0 / 5.0

    def _run_j3() -> None:
        o = persistent_cabinet_snap_autograd(
            **inp_sp, use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True,
            use_congruent_decay=True, use_cayley_schur=True, use_josephson_snap=True,
            use_bilinear_coupling=True, control_mode=False, n_iters=1, ckpt_stride=16,
        )
        o[0].pow(2).mean().backward()

    def _run_j1() -> None:
        o = persistent_cabinet_snap_autograd(
            **inp_sp, use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True,
            use_congruent_decay=False, use_cayley_schur=False, use_josephson_snap=False,
            use_bilinear_coupling=True, control_mode=False, n_iters=3, ckpt_stride=16,
        )
        o[0].pow(2).mean().backward()

    ms_j3 = _bench(_run_j3)
    ms_j1 = _bench(_run_j1)
    ms_v120 = None
    try:
        from imm_kernels.persistent_cabinet_autograd_cuda import persistent_cabinet_autograd

        def _run_v120() -> None:
            o = persistent_cabinet_autograd(
                **inp_v120, use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True,
                use_bilinear_coupling=True, control_mode=False, n_iters=1, ckpt_stride=16,
            )
            o[0].pow(2).mean().backward()

        ms_v120 = _bench(_run_v120)
    except Exception as exc:
        print(f"  (v1.20 comparison skipped: {exc})")

    # Also multi-head J3 speed at H=4, B=8, T=512
    inp_mh = _make_inputs(8, 4, t_sp, dev, g_cpu, use_u1=True, use_bi=True, use_beta=True, use_init=False, use_eta=True)

    def _run_j3_h4() -> None:
        o = persistent_cabinet_snap_autograd(
            **inp_mh, use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True,
            use_congruent_decay=True, use_cayley_schur=True, use_josephson_snap=True,
            use_bilinear_coupling=True, control_mode=False, n_iters=1, ckpt_stride=16,
        )
        o[0].pow(2).mean().backward()

    ms_j3_h4 = _bench(_run_j3_h4)
    print(f"  [B=16 H=1 T=512 Fwd+Bwd] J3={ms_j3:.2f} ms | J1(n=3)={ms_j1:.2f} ms | "
          f"v1.20(n=1)={ms_v120:.2f} ms" if ms_v120 is not None else f"  J3={ms_j3:.2f} ms | J1={ms_j1:.2f} ms")
    print(f"  [B=8  H=4 T=512 Fwd+Bwd] J3_H4={ms_j3_h4:.2f} ms (J1/J3={ms_j1/ms_j3:.2f}x)")
    report["speed_benchmarks"] = {
        "J3_B16_H1_T512_ms": ms_j3,
        "J1_B16_H1_T512_ms": ms_j1,
        "v120_B16_H1_T512_ms": ms_v120,
        "J3_B8_H4_T512_ms": ms_j3_h4,
        "J1_over_J3_speedup": ms_j1 / ms_j3,
    }
    return report


if __name__ == "__main__":
    enforce_strict_fp32()
    dev = torch.device("cuda:0")
    print(f"Device: {torch.cuda.get_device_name(dev)}, cap={torch.cuda.get_device_capability(dev)}")
    rep = _run_e2e_and_smem_tests(dev)
    out_dir = os.path.join(os.environ.get("IMM_SCRATCH_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scratch")), "v1_21_snap_results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "kernel_self_test_snap.json")
    existing: dict[str, Any] = {}
    if os.path.exists(out_path):
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = {}
    existing[rep["device_name"]] = rep
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)
    print(f"Saved Snap self-test report to {out_path}")
    print("ALL_V1_21_SNAP_CUDA_TESTS_PASSED")
