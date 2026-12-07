"""Segment-Checkpointed IEEE FP32 Forward + Backward CUDA C++ Kernels for IMM Cabinets (v1.20:1).

Strict Governance:
  * Strict IEEE FP32 (allow_tf32=False, no fast-math compiler flags or intrinsics).
  * NVRTC runtime CUBIN compilation targeting current GPU arch (sm_86 / sm_120 / etc.).
  * Deterministic per-stream shared parameter gradient accumulation: shared parameter
    gradients accumulate per-stream into [B, ...] buffers and reduce deterministically in
    PyTorch via .sum(dim=0, dtype=torch.float64).to(torch.float32) -> 0.0 repeat bwd diff.
  * Segment checkpointing with stride C in {8, 16, 32} (default 16): O(B * ceil(T/C))
    global activation state and chunk-local SRAM replay inside a single backward kernel.
  * Zero scaffolds: scaffold-free unmasked attention, no value clamping, no mu detach.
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
    """Build non-diff Schur buffers (Z_roots[4,32,32], w_roots[4,16])."""
    dev = g_roots.device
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
    c_cb: torch.Tensor | None = None,
    p_cb: torch.Tensor | None = None,
    phi: torch.Tensor | None = None,
    psi: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    mu_slots: torch.Tensor | None = None,
    use_u1_sinks: bool = True,
    use_mid_xattn: bool = True,
    use_bilinear_coupling: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference for the 8-stage affine monoid + Jacobian + midpoint XAttn."""
    b = v0.shape[0]
    dev, out_dt = v0.device, v0.dtype
    # Evaluate Padé matrix_exp and 32x32 rotations in FP64 internally to avoid FP32 drift across long rollouts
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
        theta = beta_v * torch.bmm(phi, m.unsqueeze(-1)).squeeze(-1)
        sig_e = torch.sigmoid(erase_logit + torch.bmm(psi, m.unsqueeze(-1)).squeeze(-1))
        erase_eff = beta_v * sig_e
    else:
        theta = beta_v * alpha * m
        sig_e = torch.sigmoid(erase_logit)
        erase_eff = beta_v * sig_e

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

    r_mats = []
    for k in range(K_STAGES):
        r_mats.append(torch.matrix_exp(theta[:, k].view(b, 1, 1) * gens[k].unsqueeze(0)))

    x = torch.cat([v0.unsqueeze(-1), v0.new_zeros(b, D_STATE, K_STAGES)], dim=-1)
    for k in range(K_STAGES):
        rk_x = torch.bmm(r_mats[k], x)
        r_v = rk_x[..., 0]
        rk_j = rk_x[..., 1:]
        u_k = torch.matmul(r_v, gens[k].transpose(-1, -2))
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


def reference_cabinet_rollout(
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
    c_cb: torch.Tensor | None = None,
    p_cb: torch.Tensor | None = None,
    phi: torch.Tensor | None = None,
    psi: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    init_state: tuple[torch.Tensor, ...] | None = None,
    use_u1_sinks: bool = True,
    use_mid_xattn: bool = True,
    use_vec_riccati: bool = True,
    use_bilinear_coupling: bool = False,
    control_mode: bool = False,
    n_iters: int = 1,
    gamma_prior: float = 0.3,
    damping: float = 0.02,
) -> tuple[torch.Tensor, ...]:
    """Pure-PyTorch FP32 reference matching PersistentCabinetAutograd bit-for-math."""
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
                            c_cb=ccb_p, p_cb=pcb_p, phi=phi_p, psi=psi_p, beta=beta_p,
                            mu_slots=mu_slots if use_mid_xattn else None,
                            use_u1_sinks=use_u1_sinks, use_mid_xattn=use_mid_xattn,
                            use_bilinear_coupling=use_bilinear_coupling,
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
                    c_cb=ccb_p, p_cb=pcb_p, phi=phi_p, psi=psi_p, beta=beta_p,
                    mu_slots=mu_slots if use_mid_xattn else None,
                    use_u1_sinks=use_u1_sinks, use_mid_xattn=use_mid_xattn,
                    use_bilinear_coupling=use_bilinear_coupling,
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
            c_cb=c_cb[:, t] if (use_u1_sinks and c_cb is not None) else None,
            p_cb=p_cb[:, t] if (use_u1_sinks and p_cb is not None) else None,
            phi=phi[:, t] if (use_bilinear_coupling and phi is not None) else None,
            psi=psi[:, t] if (use_bilinear_coupling and psi is not None) else None,
            beta=beta_t if beta is not None else None,
            mu_slots=mu_slots if use_mid_xattn else None,
            use_u1_sinks=use_u1_sinks,
            use_mid_xattn=use_mid_xattn,
            use_bilinear_coupling=use_bilinear_coupling,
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


def reference_kv_ring(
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
    """Pure-PyTorch FP32 reference for HybridKVRingAutograd."""
    b, t_len, d_kv = q_all.shape
    inv_sqrt = 1.0 / math.sqrt(float(d_kv))
    g_seq = g_all.view(b, t_len, 1)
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


# ==============================================================================
# CUDA C++ Kernel Source (Strict IEEE FP32, NVRTC)
# ==============================================================================

_CUDA_AUTOGRAD_SRC = r"""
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
    int rem = s;
    while (rem >= (8 - r)) { rem -= (8 - r); r++; }
    c = r + rem;
}

__device__ __forceinline__ void pack_sym8(const float M[8][8], float out[36]) {
    int idx = 0;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        #pragma unroll
        for (int c = r; c < 8; ++c) {
            out[idx++] = 0.5f * (M[r][c] + M[c][r]);
        }
    }
}

__device__ __forceinline__ void unpack_sym8(const float in[36], float M[8][8]) {
    int idx = 0;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        #pragma unroll
        for (int c = r; c < 8; ++c) {
            float v = in[idx++];
            M[r][c] = v;
            M[c][r] = v;
        }
    }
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
// 8x8 Cholesky, Solve, Inverse, and Riccati Forward + Backward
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
    float tmp[8][8],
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
    warp_matmul_abc8(lam_out, tmp_M, lam_out, tmp_L, tmp_P, lane);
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
    warp_matmul_abc8(tmp_M, tmp_P, tmp_M, tmp_L, d_lam_in, lane);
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

// ------------------------------------------------------------------------------
// Mid-Trunk Cross-Attention Forward + Backward (with Jacobian propagation)
// ------------------------------------------------------------------------------

__device__ __forceinline__ void warp_xattn_fwd(
    float x_sh[9][32],
    const float mu_slots[8][8],
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    float gamma_attn,
    float k_proj[8][16],
    float v_proj[8][32],
    float q_vec[16],
    float kbar[16],
    float attn_w[8],
    int lane
) {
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
    float d_w_q[16][32],
    float d_w_k[16][8],
    float d_w_v[32][8],
    float& d_gamma_attn,
    float k_proj[8][16],
    float v_proj[8][32],
    float q_vec[16],
    float kbar[16],
    float attn_w[8],
    float d_k[8][16],
    float d_v[8][32],
    float d_q[16],
    float d_kbar[16],
    float d_w[8],
    float d_s[8],
    int lane
) {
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
            d_w_q[p][lane] += dqp * x_in[col][lane];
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
        d_w_q[p][lane] += dqp * x_in[0][lane];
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
        d_w_k[p][l] += acc;
    }
    for (int idx = lane; idx < 32 * 8; idx += 32) {
        int d = idx >> 3, l = idx & 7;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(d_v[j][d], mu_slots[j][l], acc);
        d_w_v[d][l] += acc;
    }
    __syncwarp(0xffffffffu);
}

// ------------------------------------------------------------------------------
// 8-Stage Affine Monoid + Jacobian Forward & Exact Reverse-Mode Backward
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
    float& thk,
    float dtheta[8],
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
            dtheta[l] = beta_t * phkl;
        }
        thk = beta_t * ph_dot;
        sig_e = dev_sigmoid(__ldg(&erase_logit[k]) + ps_dot);
        ek = beta_t * sig_e;
    } else {
        float alk = __ldg(&alpha[k]);
        thk = beta_t * alk * mk;
        #pragma unroll
        for (int l = 0; l < 8; ++l) dtheta[l] = (l == k) ? (beta_t * alk) : 0.0f;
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
    int use_u1_sinks,
    int use_bilinear,
    int lane
) {
    float thk, dtheta[8], sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho[8];
    monoid_stage_eval_params(
        k, m_vec, alpha, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta_t,
        use_u1_sinks, use_bilinear, lane,
        thk, dtheta, sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho
    );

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
        float ca = cosf(ang);
        float sa = sinf(ang);
        float yv = y[0];
        float yvp = __shfl_xor_sync(0xffffffffu, yv, 1);
        float ryv = is_odd ? (-sa * yvp + ca * yv) : (ca * yv + sa * yvp);
        float ryvp = __shfl_xor_sync(0xffffffffu, ryv, 1);
        float tyv = is_odd ? (-rw * ryvp) : (rw * ryvp);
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
    int use_u1_sinks,
    int use_bilinear,
    float d_m[8],
    float* __restrict__ d_alpha,
    float* __restrict__ d_erase_logit,
    float* __restrict__ d_p_anc,
    float* __restrict__ d_c_cb,
    float* __restrict__ d_p_cb,
    float* __restrict__ d_phi,
    float* __restrict__ d_psi,
    float& d_beta_t,
    float d_torus_theta[4][16],
    float* __restrict__ d_B_schur,
    int lane
) {
    float thk, dtheta[8], sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho[8];
    monoid_stage_eval_params(
        k, m_vec, alpha, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta_t,
        use_u1_sinks, use_bilinear, lane,
        thk, dtheta, sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho
    );

    const int hd = lane >> 1;
    const int is_odd = lane & 1;

    float rv, rj[8], uk;
    float y_in[9], ry[9];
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
        float ca = cosf(ang);
        float sa = sinf(ang);
        #pragma unroll
        for (int c = 0; c < 9; ++c) {
            float yc = y_in[c];
            float ycp = __shfl_xor_sync(0xffffffffu, yc, 1);
            ry[c] = is_odd ? (-sa * ycp + ca * yc) : (ca * yc + sa * ycp);
            scr_x[c][lane] = ry[c];
        }
        __syncwarp(0xffffffffu);
        float ryvp = __shfl_xor_sync(0xffffffffu, ry[0], 1);
        float tyv = is_odd ? (-rw * ryvp) : (rw * ryvp);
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
        scr_x[0][lane] = tyv;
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
        if (is_odd == 0 && in_band) d_torus_theta[k][hd] += dw_direct + thk * pair_rot;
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
        float ca = cosf(ang);
        float sa = sinf(ang);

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
        float dtyvp = __shfl_xor_sync(0xffffffffu, d_tyv, 1);
        d_ry[0] += is_odd ? (rw * dtyvp) : (-rw * dtyvp);

        float dthk_lane = 0.0f;
        #pragma unroll
        for (int c = 0; c < 9; ++c) {
            float ryp = __shfl_xor_sync(0xffffffffu, ry[c], 1);
            float bry = is_odd ? (-rw * ryp) : (rw * ryp);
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
                float u = 0.5f * (m00 + m11);
                float v = 0.5f * (m01 - m10);
                float x = 0.5f * (m00 - m11);
                float yv = 0.5f * (m01 + m10);
                float apb = 0.5f * (a + b);
                float amb = 0.5f * (a - b);
                float cs1 = cosf(apb), sn1 = -sinf(apb);
                float cs2 = cosf(amb), sn2 = -sinf(amb);
                float sm = dev_sinc(amb);
                float sp = dev_sinc(apb);
                float mp00 = cs1 * u - sn1 * v;
                float mp01 = cs1 * v + sn1 * u;
                float mm00 = cs2 * x + sn2 * yv;
                float mm01 = cs2 * yv - sn2 * x;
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
// Unit Test Kernels (Per-Block Forward + Backward Verification)
// ------------------------------------------------------------------------------

extern "C" __global__ void test_chol8_solve_bwd_kernel(
    int N,
    const float* __restrict__ A_in,
    const float* __restrict__ b_in,
    const float* __restrict__ d_x_in,
    float* __restrict__ x_out,
    float* __restrict__ d_A_out,
    float* __restrict__ d_b_out
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int lane = threadIdx.x;
    __shared__ float A[8][8], L[8][8], x[8], b[8], dx[8], db[8];
    if (lane < 8) {
        b[lane] = b_in[n * 8 + lane];
        dx[lane] = d_x_in[n * 8 + lane];
        for (int j = 0; j < 8; ++j) {
            A[lane][j] = 0.5f * (A_in[n * 64 + lane * 8 + j] + A_in[n * 64 + j * 8 + lane]);
        }
    }
    __syncwarp(0xffffffffu);
    warp_chol8(A, L, lane);
    warp_chol8_solve_vec(L, b, x, lane);
    warp_chol8_solve_vec(L, dx, db, lane);
    if (lane < 8) {
        x_out[n * 8 + lane] = x[lane];
        d_b_out[n * 8 + lane] = db[lane];
        for (int j = 0; j < 8; ++j) {
            d_A_out[n * 64 + lane * 8 + j] = -0.5f * (db[lane] * x[j] + x[lane] * db[j]);
        }
    }
}

extern "C" __global__ void test_riccati_bwd_kernel(
    int N,
    const float* __restrict__ lam_in,
    const float* __restrict__ theta_q,
    const float* __restrict__ beta_in,
    const float* __restrict__ d_lam_out_in,
    float* __restrict__ lam_out,
    float* __restrict__ d_lam_in_out,
    float* __restrict__ d_theta_q_per_b,
    float* __restrict__ d_beta_out
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int lane = threadIdx.x;
    __shared__ float lin[8][8], lout[8][8], dlout[8][8], dlin[8][8], tL[8][8], tP[8][8], tM[8][8];
    __shared__ float dtq[8];
    __shared__ float dbeta;
    if (lane < 8) {
        dtq[lane] = 0.0f;
        for (int j = 0; j < 8; ++j) {
            lin[lane][j] = lam_in[n * 64 + lane * 8 + j];
            dlout[lane][j] = d_lam_out_in[n * 64 + lane * 8 + j];
        }
    }
    if (lane == 0) dbeta = 0.0f;
    __syncwarp(0xffffffffu);
    float bt = beta_in[n];
    warp_riccati_fwd(lin, theta_q, bt, lout, tL, tP, lane);
    warp_riccati_bwd(lin, lout, dlout, theta_q, bt, dlin, dtq, dbeta, tL, tP, tM, lane);
    if (lane < 8) {
        d_theta_q_per_b[n * 8 + lane] = dtq[lane];
        for (int j = 0; j < 8; ++j) {
            lam_out[n * 64 + lane * 8 + j] = lout[lane][j];
            d_lam_in_out[n * 64 + lane * 8 + j] = dlin[lane][j];
        }
    }
    if (lane == 0) d_beta_out[n] = dbeta;
}

extern "C" __global__ void test_xattn_jac_bwd_kernel(
    int N,
    float gamma_attn,
    const float* __restrict__ v_in,
    const float* __restrict__ j_in,
    const float* __restrict__ mu_in,
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    const float* __restrict__ dv_out,
    const float* __restrict__ dj_out,
    float* __restrict__ v_out,
    float* __restrict__ j_out,
    float* __restrict__ dv_in,
    float* __restrict__ dj_in,
    float* __restrict__ dmu_in,
    float* __restrict__ dwq_per_n,
    float* __restrict__ dwk_per_n,
    float* __restrict__ dwv_per_n,
    float* __restrict__ dgamma_per_n
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int lane = threadIdx.x;
    __shared__ float x_in[9][32], x_fwd[9][32], dx[9][32], mu[8][8], dmu[8][8];
    __shared__ float dwq[16][32], dwk[16][8], dwv[32][8], dgam;
    __shared__ float kp[8][16], vp[8][32], qv[16], kb[16], aw[8];
    __shared__ float dk[8][16], dv[8][32], dq[16], dkb[16], dw[8], ds[8];

    x_in[0][lane] = v_in[n * 32 + lane];
    x_fwd[0][lane] = x_in[0][lane];
    dx[0][lane] = dv_out[n * 32 + lane];
    for (int c = 0; c < 8; ++c) {
        x_in[1 + c][lane] = j_in[n * 256 + lane * 8 + c];
        x_fwd[1 + c][lane] = x_in[1 + c][lane];
        dx[1 + c][lane] = dj_out[n * 256 + lane * 8 + c];
    }
    if (lane < 8) {
        for (int l = 0; l < 8; ++l) {
            mu[lane][l] = mu_in[n * 64 + lane * 8 + l];
            dmu[lane][l] = 0.0f;
        }
    }
    for (int idx = lane; idx < 16 * 32; idx += 32) dwq[idx >> 5][idx & 31] = 0.0f;
    for (int idx = lane; idx < 16 * 8; idx += 32) dwk[idx >> 3][idx & 7] = 0.0f;
    for (int idx = lane; idx < 32 * 8; idx += 32) dwv[idx >> 3][idx & 7] = 0.0f;
    if (lane == 0) dgam = 0.0f;
    __syncwarp(0xffffffffu);

    warp_xattn_fwd(x_fwd, mu, w_q, w_k, w_v, gamma_attn, kp, vp, qv, kb, aw, lane);
    v_out[n * 32 + lane] = x_fwd[0][lane];
    for (int c = 0; c < 8; ++c) j_out[n * 256 + lane * 8 + c] = x_fwd[1 + c][lane];

    warp_xattn_bwd(
        x_in, dx, mu, w_q, w_k, w_v, gamma_attn,
        dmu, dwq, dwk, dwv, dgam,
        kp, vp, qv, kb, aw, dk, dv, dq, dkb, dw, ds, lane
    );
    dv_in[n * 32 + lane] = dx[0][lane];
    for (int c = 0; c < 8; ++c) dj_in[n * 256 + lane * 8 + c] = dx[1 + c][lane];
    if (lane < 8) {
        for (int l = 0; l < 8; ++l) dmu_in[n * 64 + lane * 8 + l] = dmu[lane][l];
    }
    for (int idx = lane; idx < 16 * 32; idx += 32) dwq_per_n[n * 512 + idx] = dwq[idx >> 5][idx & 31];
    for (int idx = lane; idx < 16 * 8; idx += 32) dwk_per_n[n * 128 + idx] = dwk[idx >> 3][idx & 7];
    for (int idx = lane; idx < 32 * 8; idx += 32) dwv_per_n[n * 256 + idx] = dwv[idx >> 3][idx & 7];
    if (lane == 0) dgamma_per_n[n] = dgam;
}

extern "C" __global__ void test_monoid_stage_bwd_kernel(
    int N,
    int use_u1_sinks,
    int use_mid_xattn,
    int use_bilinear,
    float gamma_attn,
    const float* __restrict__ v0_in,
    const float* __restrict__ al_in,
    const float* __restrict__ el_in,
    const float* __restrict__ pa_in,
    const float* __restrict__ ccb_in,
    const float* __restrict__ pcb_in,
    const float* __restrict__ phi_in,
    const float* __restrict__ psi_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ m_in,
    const float* __restrict__ mu_in,
    const float* __restrict__ torus_theta,
    const float* __restrict__ root_z,
    const float* __restrict__ root_w,
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    const float* __restrict__ dv_out,
    const float* __restrict__ dj_out,
    float* __restrict__ v_out,
    float* __restrict__ j_out,
    float* __restrict__ dv0_in,
    float* __restrict__ dal_in,
    float* __restrict__ del_in,
    float* __restrict__ dpa_in,
    float* __restrict__ dccb_in,
    float* __restrict__ dpcb_in,
    float* __restrict__ dphi_in,
    float* __restrict__ dpsi_in,
    float* __restrict__ dbeta_in,
    float* __restrict__ dm_in,
    float* __restrict__ dmu_in,
    float* __restrict__ dtorus_per_n,
    float* __restrict__ dB_schur_per_n,
    float* __restrict__ dwq_per_n,
    float* __restrict__ dwk_per_n,
    float* __restrict__ dwv_per_n,
    float* __restrict__ dgamma_per_n
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int lane = threadIdx.x;
    __shared__ float stage_x[9][9][32], d_x[9][32], scr_x[9][32];
    __shared__ float m_vec[8], dm[8], mu[8][8], dmu[8][8];
    __shared__ float dtor[4][16], dwq[16][32], dwk[16][8], dwv[32][8], dgam, dbeta;
    __shared__ float kp[8][16], vp[8][32], qv[16], kb[16], aw[8];
    __shared__ float dk[8][16], dv[8][32], dq[16], dkb[16], dw[8], ds[8];

    if (lane < 8) {
        m_vec[lane] = m_in[n * 8 + lane];
        dm[lane] = 0.0f;
        dal_in[n * 8 + lane] = 0.0f;
        del_in[n * 8 + lane] = 0.0f;
        if (use_u1_sinks) dccb_in[n * 8 + lane] = 0.0f;
        for (int l = 0; l < 8; ++l) {
            mu[lane][l] = mu_in[n * 64 + lane * 8 + l];
            dmu[lane][l] = 0.0f;
        }
    }
    for (int idx = lane; idx < 64; idx += 32) dtor[idx >> 4][idx & 15] = 0.0f;
    for (int idx = lane; idx < 16 * 32; idx += 32) dwq[idx >> 5][idx & 31] = 0.0f;
    for (int idx = lane; idx < 16 * 8; idx += 32) dwk[idx >> 3][idx & 7] = 0.0f;
    for (int idx = lane; idx < 32 * 8; idx += 32) dwv[idx >> 3][idx & 7] = 0.0f;
    for (int idx = lane; idx < 4 * 1024; idx += 32) dB_schur_per_n[n * 4096 + idx] = 0.0f;
    if (lane == 0) { dgam = 0.0f; dbeta = 0.0f; }

    for (int k = 0; k < 8; ++k) {
        dpa_in[n * 256 + k * 32 + lane] = 0.0f;
        if (use_u1_sinks) dpcb_in[n * 256 + k * 32 + lane] = 0.0f;
    }
    if (use_bilinear) {
        for (int idx = lane; idx < 64; idx += 32) {
            dphi_in[n * 64 + idx] = 0.0f;
            dpsi_in[n * 64 + idx] = 0.0f;
        }
    }

    stage_x[0][0][lane] = v0_in[n * 32 + lane];
    for (int c = 1; c <= 8; ++c) stage_x[0][c][lane] = 0.0f;
    __syncwarp(0xffffffffu);

    const float* al_p = al_in + n * 8;
    const float* el_p = el_in + n * 8;
    const float* pa_p = pa_in + n * 256;
    const float* ccb_p = use_u1_sinks ? (ccb_in + n * 8) : nullptr;
    const float* pcb_p = use_u1_sinks ? (pcb_in + n * 256) : nullptr;
    const float* phi_p = use_bilinear ? (phi_in + n * 64) : nullptr;
    const float* psi_p = use_bilinear ? (psi_in + n * 64) : nullptr;
    float bt = beta_in[n];

    for (int k = 0; k < 8; ++k) {
        if (k == 4 && use_mid_xattn) {
            for (int c = 0; c < 9; ++c) stage_x[8][c][lane] = stage_x[4][c][lane];
            __syncwarp(0xffffffffu);
            warp_xattn_fwd(stage_x[8], mu, w_q, w_k, w_v, gamma_attn, kp, vp, qv, kb, aw, lane);
            for (int c = 0; c < 9; ++c) scr_x[c][lane] = stage_x[8][c][lane];
        } else {
            for (int c = 0; c < 9; ++c) scr_x[c][lane] = stage_x[k][c][lane];
        }
        __syncwarp(0xffffffffu);
        monoid_stage_fwd_one(
            k, scr_x, m_vec, al_p, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
            torus_theta, root_z, root_w, use_u1_sinks, use_bilinear, lane
        );
        if (k < 7) {
            for (int c = 0; c < 9; ++c) stage_x[k + 1][c][lane] = scr_x[c][lane];
            __syncwarp(0xffffffffu);
        }
    }
    v_out[n * 32 + lane] = scr_x[0][lane];
    for (int c = 0; c < 8; ++c) j_out[n * 256 + lane * 8 + c] = scr_x[1 + c][lane];

    d_x[0][lane] = dv_out[n * 32 + lane];
    for (int c = 0; c < 8; ++c) d_x[1 + c][lane] = dj_out[n * 256 + lane * 8 + c];
    __syncwarp(0xffffffffu);

    float* dal_p = dal_in + n * 8;
    float* del_p = del_in + n * 8;
    float* dpa_p = dpa_in + n * 256;
    float* dccb_p = use_u1_sinks ? (dccb_in + n * 8) : nullptr;
    float* dpcb_p = use_u1_sinks ? (dpcb_in + n * 256) : nullptr;
    float* dphi_p = use_bilinear ? (dphi_in + n * 64) : nullptr;
    float* dpsi_p = use_bilinear ? (dpsi_in + n * 64) : nullptr;
    float* dB_p = dB_schur_per_n + n * 4096;

    for (int k = 7; k >= 0; --k) {
        const float (*xin)[32] = (k == 4 && use_mid_xattn) ? stage_x[8] : stage_x[k];
        monoid_stage_bwd_one(
            k, xin, d_x, scr_x, m_vec, al_p, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
            torus_theta, root_z, root_w, use_u1_sinks, use_bilinear,
            dm, dal_p, del_p, dpa_p, dccb_p, dpcb_p, dphi_p, dpsi_p, dbeta,
            dtor, dB_p, lane
        );
        if (k == 4 && use_mid_xattn) {
            warp_xattn_bwd(
                stage_x[4], d_x, mu, w_q, w_k, w_v, gamma_attn,
                dmu, dwq, dwk, dwv, dgam,
                kp, vp, qv, kb, aw, dk, dv, dq, dkb, dw, ds, lane
            );
        }
    }

    dv0_in[n * 32 + lane] = d_x[0][lane];
    if (lane < 8) {
        dm_in[n * 8 + lane] = dm[lane];
        for (int l = 0; l < 8; ++l) dmu_in[n * 64 + lane * 8 + l] = dmu[lane][l];
    }
    if (lane == 0) dbeta_in[n] = dbeta;
    for (int idx = lane; idx < 64; idx += 32) dtorus_per_n[n * 64 + idx] = dtor[idx >> 4][idx & 15];
    for (int idx = lane; idx < 16 * 32; idx += 32) dwq_per_n[n * 512 + idx] = dwq[idx >> 5][idx & 31];
    for (int idx = lane; idx < 16 * 8; idx += 32) dwk_per_n[n * 128 + idx] = dwk[idx >> 3][idx & 7];
    for (int idx = lane; idx < 32 * 8; idx += 32) dwv_per_n[n * 256 + idx] = dwv[idx >> 3][idx & 7];
    if (lane == 0) dgamma_per_n[n] = dgam;
}

// ------------------------------------------------------------------------------
// Op 1: Persistent Cabinet Forward + Segment-Checkpointed Backward Kernels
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
    float kp[8][16];
    float vp[8][32];
    float qv[16];
    float kb[16];
    float aw[8];
    float r_t[8];
};

__device__ __forceinline__ void eval_phase1_gn(
    int b, int t, int T, int n_iters,
    int use_u1_sinks, int use_mid_xattn, int use_vec_riccati, int use_bilinear, int control_mode,
    int has_beta, float gamma_prior, float damping,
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
    const float mu_slots[8][8],
    const float lam_slots[8][36],
    const float g_bar[8][8],
    const float v_prev[32],
    const float jac_prev[32][8],
    const float d_prev_st[8],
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
    float kp[8][16], float vp[8][32], float qv[16], float kb[16], float aw[8],
    float* __restrict__ g_bar_out,
    float* __restrict__ mu_gn_hist,
    int tid
) {
    int warp = tid >> 5;
    int lane = tid & 31;
    int bt_idx = b * T + t;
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
        int bp_idx = b * T + last_valid_t_in;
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
                            warp_xattn_fwd(stage_x, mu_slots, w_q, w_k, w_v, gamma_attn, kp, vp, qv, kb, aw, lane);
                        }
                        monoid_stage_fwd_one(
                            k, stage_x, mu_gn,
                            alpha + bp_idx * 8, erase_logit + bp_idx * 8, p_anc + bp_idx * 256,
                            use_u1_sinks ? (c_cb + bp_idx * 8) : nullptr,
                            use_u1_sinks ? (p_cb + bp_idx * 256) : nullptr,
                            use_bilinear ? (phi + bp_idx * 64) : nullptr,
                            use_bilinear ? (psi + bp_idx * 64) : nullptr,
                            has_beta ? beta[bp_idx] : 1.0f,
                            torus_theta, root_z, root_w, use_u1_sinks, use_bilinear, lane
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
                    warp_xattn_fwd(stage_x, mu_slots, w_q, w_k, w_v, gamma_attn, kp, vp, qv, kb, aw, lane);
                }
                monoid_stage_fwd_one(
                    k, stage_x, mu_gn,
                    alpha + bp_idx * 8, erase_logit + bp_idx * 8, p_anc + bp_idx * 256,
                    use_u1_sinks ? (c_cb + bp_idx * 8) : nullptr,
                    use_u1_sinks ? (p_cb + bp_idx * 256) : nullptr,
                    use_bilinear ? (phi + bp_idx * 64) : nullptr,
                    use_bilinear ? (psi + bp_idx * 64) : nullptr,
                    has_beta ? beta[bp_idx] : 1.0f,
                    torus_theta, root_z, root_w, use_u1_sinks, use_bilinear, lane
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
    int B, int T, int ckpt_stride, int num_chunks, int n_iters,
    int use_u1_sinks, int use_mid_xattn, int use_vec_riccati, int use_bilinear, int control_mode,
    int has_beta, int has_init_state, int save_ckpt_flag,
    float gamma_prior, float damping, float gamma_attn,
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
    const float* __restrict__ theta_q,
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
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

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
            S.cur.mu_slots[tid >> 3][tid & 7] = mu_slots_0[b * 64 + tid];
            S.cur.g_bar[tid >> 3][tid & 7] = g_bar_0[b * 64 + tid];
        }
        for (int idx = tid; idx < 8 * 36; idx += 128) {
            int d = idx / 36, s = idx % 36, r, c;
            sym_rc(s, r, c);
            int base = b * 512 + d * 64;
            S.cur.lam_slots[d][s] = 0.5f * (lam_slots_0[base + r * 8 + c] + lam_slots_0[base + c * 8 + r]);
        }
        if (tid < 32) S.cur.v_prev[tid] = v_prev_0[b * 32 + tid];
        for (int idx = tid; idx < 256; idx += 128) S.cur.jac_prev[idx >> 3][idx & 7] = jac_prev_0[b * 256 + idx];
        if (tid < 8) S.cur.d_prev_st[tid] = d_prev_st_0[b * 8 + tid];
        if (tid < 36) {
            int r, c;
            sym_rc(tid, r, c);
            S.cur.lam_last[tid] = 0.5f * (lam_last_0[b * 64 + r * 8 + c] + lam_last_0[b * 64 + c * 8 + r]);
        }
        if (tid == 0) {
            S.cur.started = (started_0[b] != 0) ? 1 : 0;
            S.cur.last_valid_t = -1;
        }
    }
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        if (save_ckpt_flag && (t % ckpt_stride) == 0) save_ckpt(S.cur, &ckpt_buf[b * num_chunks + (t / ckpt_stride)], tid);
        __syncthreads();

        int bt_idx = b * T + t;
        int val = (valid_blk[bt_idx] != 0) ? 1 : 0;
        if (!val) {
            if (tid < 32) v_hat_seq[bt_idx * 32 + tid] = v_seq[bt_idx * 32 + tid];
            __syncthreads();
            continue;
        }

        if (S.cur.started) {
            eval_phase1_gn(
                b, t, T, n_iters, use_u1_sinks, use_mid_xattn, use_vec_riccati, use_bilinear, control_mode,
                has_beta, gamma_prior, damping,
                v_seq, v0_seq, alpha, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta,
                torus_theta, root_z, root_w, w_q, w_k, w_v, gamma_attn, theta_q,
                S.cur.mu_slots, S.cur.lam_slots, S.cur.g_bar, S.cur.v_prev, S.cur.jac_prev, S.cur.d_prev_st,
                S.cur.last_valid_t,
                S.lam_p_raw, S.lam_p, S.lam_upd, S.L, S.P, S.tmp,
                S.mu_pr, S.mu_gn, S.delta, S.rhs, S.g_hat, S.g_bar_prev,
                S.stage_x, S.kp, S.vp, S.qv, S.kb, S.aw,
                &S.cur.g_bar[0][0], nullptr, tid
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

        if (warp == 0) {
            S.stage_x[0][lane] = v0_seq[bt_idx * 32 + lane];
            for (int c = 1; c <= 8; ++c) S.stage_x[c][lane] = 0.0f;
            __syncwarp(0xffffffffu);
            for (int k = 0; k < 8; ++k) {
                if (k == 4 && use_mid_xattn) {
                    warp_xattn_fwd(S.stage_x, S.cur.mu_slots, w_q, w_k, w_v, gamma_attn, S.kp, S.vp, S.qv, S.kb, S.aw, lane);
                }
                monoid_stage_fwd_one(
                    k, S.stage_x, S.mu_cur,
                    alpha + bt_idx * 8, erase_logit + bt_idx * 8, p_anc + bt_idx * 256,
                    use_u1_sinks ? (c_cb + bt_idx * 8) : nullptr,
                    use_u1_sinks ? (p_cb + bt_idx * 256) : nullptr,
                    use_bilinear ? (phi + bt_idx * 64) : nullptr,
                    use_bilinear ? (psi + bt_idx * 64) : nullptr,
                    has_beta ? beta[bt_idx] : 1.0f,
                    torus_theta, root_z, root_w, use_u1_sinks, use_bilinear, lane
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
        v_last_out[b * 32 + tid] = vp;
        v_prev_T[b * 32 + tid] = vp;
    }
    for (int idx = tid; idx < 256; idx += 128) {
        float jp = S.cur.jac_prev[idx >> 3][idx & 7];
        jac_last_out[b * 256 + idx] = jp;
        jac_prev_T[b * 256 + idx] = jp;
    }
    if (tid < 64) {
        int r = tid >> 3, c = tid & 7;
        lam_last_out[b * 64 + tid] = S.cur.lam_last[sym_idx(r, c)];
        mu_slots_T[b * 64 + tid] = S.cur.mu_slots[r][c];
        g_bar_T[b * 64 + tid] = S.cur.g_bar[r][c];
    }
    for (int idx = tid; idx < 512; idx += 128) {
        int d = idx >> 6, rem = idx & 63, r = rem >> 3, c = rem & 7;
        lam_slots_T[b * 512 + idx] = S.cur.lam_slots[d][sym_idx(r, c)];
    }
    if (tid < 8) d_prev_st_T[b * 8 + tid] = S.cur.d_prev_st[tid];
    if (tid == 0) {
        started_T[b] = (S.cur.started != 0) ? 1 : 0;
        last_valid_t_out[b] = S.cur.last_valid_t;
    }
}

struct alignas(16) StepTape {
    float v_prev_in[32];     // 128 B
    float jac_prev_in[32][8];// 1024 B
    float d_prev_st_in[8];   // 32 B
    float delta[8];          // 32 B
    float lam_p_raw[36];     // 144 B
    float lam_p[36];         // 144 B
    float lam_upd[36];       // 144 B
    int started_in;          // 4 B
    int cont;                // 4 B
    int valid;               // 4 B
    int last_valid_t_in;     // 4 B -> 1664 B
};

struct alignas(16) SubSnap {
    float mu_slots[8][8];    // 256 B
    float lam_slots[8][36];  // 1152 B
    float g_bar[8][8];       // 256 B -> 1664 B
};

struct alignas(16) BwdFixed {
    union {
        struct {
            StateCkpt rep;
            float stage_x[9][32];
        } r;
        struct {
            float stage_x[9][9][32]; // 10368 B
            float d_x[9][32];        // 1152 B
            float scr_x[9][32];      // 1152 B
        } m;
    } u; // 12672 B
    float d_mu_slots[8][8];      // 256 B
    float d_lam_slots[8][8][8];  // 2048 B
    float d_g_bar[8][8];         // 256 B
    float d_v_prev[32];          // 128 B
    float d_jac_prev[32][8];     // 1024 B
    float d_d_prev_st[8];        // 32 B
    float d_r_t[8];              // 32 B
    float lam_A[8][8];           // 256 B
    float lam_B[8][8];           // 256 B
    float lam_C[8][8];           // 256 B
    float lam_L[8][8];           // 256 B
    float lam_P[8][8];           // 256 B
    float lam_D[8][8];           // 256 B
    float mu_cur[8];             // 32 B
    float d_mu_cur[8];           // 32 B
    float r_t[8];                // 32 B
    float mu_post[8][8];         // 256 B
    float vec_a[8], vec_b[8], vec_c[8], vec_d[8]; // 128 B
    float d_wq_loc[16][32];      // 2048 B
    float d_wk_loc[16][8];       // 512 B
    float d_wv_loc[32][8];       // 1024 B
    float d_torus_loc[4][16];    // 256 B
    float d_theta_q_loc[8];      // 32 B
    float d_gamma_attn_loc;      // 4 B
    float d_beta_tmp;            // 4 B
    float xattn_kp[8][16];       // 512 B
    float xattn_vp[8][32];       // 1024 B
    float xattn_dk[8][16];       // 512 B
    float xattn_dv[8][32];       // 1024 B
    float xattn_qv[16], xattn_kb[16], xattn_dq[16], xattn_dkb[16]; // 256 B
    float xattn_aw[8], xattn_dw[8], xattn_ds[8]; // 96 B
    float g_hat_tmp[8], g_bar_prev_tmp[8]; // 64 B
};

// Helper: run forward + backward of monoid at step `idx_step` inside Phase 1 (n_iters == 3)
// Accumulates gradients into `d_mu_in`, `F.d_mu_slots`, `d_*[idx_step]`, `F.d_*_loc`, `d_B_schur_per_b`.
__device__ __forceinline__ void monoid_bwd_helper_step(
    int b, int bt_step,
    const float m_vec[8],
    const float mu_slots_xattn[8][8],
    const float d_vp_in[32],
    const float d_jp_in[32][8],
    int use_u1_sinks, int use_mid_xattn, int use_bilinear, int has_beta,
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
    float* __restrict__ d_B_schur_per_b,
    float d_m_out[8],
    int tid
) {
    int warp = tid >> 5;
    int lane = tid & 31;
    if (tid < 8) F.vec_a[tid] = 0.0f; // d_m local accumulator
    if (tid == 0) F.d_beta_tmp = 0.0f;
    __syncthreads();

    if (warp == 0) {
        const float* al_p = alpha + bt_step * 8;
        const float* el_p = erase_logit + bt_step * 8;
        const float* pa_p = p_anc + bt_step * 256;
        const float* ccb_p = use_u1_sinks ? (c_cb + bt_step * 8) : nullptr;
        const float* pcb_p = use_u1_sinks ? (p_cb + bt_step * 256) : nullptr;
        const float* phi_p = use_bilinear ? (phi + bt_step * 64) : nullptr;
        const float* psi_p = use_bilinear ? (psi + bt_step * 64) : nullptr;
        float bt = has_beta ? beta[bt_step] : 1.0f;

        F.u.m.stage_x[0][0][lane] = v0_seq[bt_step * 32 + lane];
        for (int c = 1; c <= 8; ++c) F.u.m.stage_x[0][c][lane] = 0.0f;
        __syncwarp(0xffffffffu);

        for (int k = 0; k < 8; ++k) {
            if (k == 4 && use_mid_xattn) {
                for (int c = 0; c < 9; ++c) F.u.m.stage_x[8][c][lane] = F.u.m.stage_x[4][c][lane];
                __syncwarp(0xffffffffu);
                warp_xattn_fwd(
                    F.u.m.stage_x[8], mu_slots_xattn, w_q, w_k, w_v, gamma_attn,
                    F.xattn_kp, F.xattn_vp, F.xattn_qv, F.xattn_kb, F.xattn_aw, lane
                );
                for (int c = 0; c < 9; ++c) F.u.m.scr_x[c][lane] = F.u.m.stage_x[8][c][lane];
            } else {
                for (int c = 0; c < 9; ++c) F.u.m.scr_x[c][lane] = F.u.m.stage_x[k][c][lane];
            }
            __syncwarp(0xffffffffu);
            monoid_stage_fwd_one(
                k, F.u.m.scr_x, m_vec, al_p, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
                torus_theta, root_z, root_w, use_u1_sinks, use_bilinear, lane
            );
            if (k < 7) {
                for (int c = 0; c < 9; ++c) F.u.m.stage_x[k + 1][c][lane] = F.u.m.scr_x[c][lane];
                __syncwarp(0xffffffffu);
            }
        }

        F.u.m.d_x[0][lane] = d_vp_in[lane];
        for (int c = 0; c < 8; ++c) F.u.m.d_x[1 + c][lane] = d_jp_in[lane][c];
        __syncwarp(0xffffffffu);

        float* dal_p = d_alpha + bt_step * 8;
        float* del_p = d_erase_logit + bt_step * 8;
        float* dpa_p = d_p_anc + bt_step * 256;
        float* dccb_p = use_u1_sinks ? (d_c_cb + bt_step * 8) : nullptr;
        float* dpcb_p = use_u1_sinks ? (d_p_cb + bt_step * 256) : nullptr;
        float* dphi_p = use_bilinear ? (d_phi + bt_step * 64) : nullptr;
        float* dpsi_p = use_bilinear ? (d_psi + bt_step * 64) : nullptr;
        float* dB_p = d_B_schur_per_b + b * 4096;

        for (int k = 7; k >= 0; --k) {
            const float (*xin)[32] = (k == 4 && use_mid_xattn) ? F.u.m.stage_x[8] : F.u.m.stage_x[k];
            monoid_stage_bwd_one(
                k, xin, F.u.m.d_x, F.u.m.scr_x, m_vec, al_p, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
                torus_theta, root_z, root_w, use_u1_sinks, use_bilinear,
                F.vec_a, dal_p, del_p, dpa_p, dccb_p, dpcb_p, dphi_p, dpsi_p, F.d_beta_tmp,
                F.d_torus_loc, dB_p, lane
            );
            if (k == 4 && use_mid_xattn) {
                warp_xattn_bwd(
                    F.u.m.stage_x[4], F.u.m.d_x, mu_slots_xattn, w_q, w_k, w_v, gamma_attn,
                    F.d_mu_slots, F.d_wq_loc, F.d_wk_loc, F.d_wv_loc, F.d_gamma_attn_loc,
                    F.xattn_kp, F.xattn_vp, F.xattn_qv, F.xattn_kb, F.xattn_aw,
                    F.xattn_dk, F.xattn_dv, F.xattn_dq, F.xattn_dkb, F.xattn_dw, F.xattn_ds, lane
                );
            }
        }
        d_v0_seq[bt_step * 32 + lane] += F.u.m.d_x[0][lane];
        if (has_beta && lane == 0) d_beta[bt_step] += F.d_beta_tmp;
    }
    __syncthreads();
    if (tid < 8) d_m_out[tid] += F.vec_a[tid];
    __syncthreads();
}

extern "C" __global__ void cabinet_bwd_kernel(
    int B, int T, int ckpt_stride, int num_chunks, int n_iters,
    int use_u1_sinks, int use_mid_xattn, int use_vec_riccati, int use_bilinear, int control_mode,
    int has_beta, int has_init_state,
    float gamma_prior, float damping, float gamma_attn,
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
    const float* __restrict__ theta_q,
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
    float* __restrict__ d_torus_per_b,
    float* __restrict__ d_B_schur_per_b,
    float* __restrict__ d_wq_per_b,
    float* __restrict__ d_wk_per_b,
    float* __restrict__ d_wv_per_b,
    float* __restrict__ d_gamma_per_b,
    float* __restrict__ d_theta_q_per_b,
    float* __restrict__ d_mu_slots_0,
    float* __restrict__ d_lam_slots_0,
    float* __restrict__ d_g_bar_0,
    float* __restrict__ d_v_prev_0,
    float* __restrict__ d_jac_prev_0,
    float* __restrict__ d_d_prev_st_0,
    float* __restrict__ d_lam_last_0
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    extern __shared__ unsigned char smem_raw[];
    BwdFixed& F = *reinterpret_cast<BwdFixed*>(smem_raw);
    int n_sub = (ckpt_stride + 3) / 4;
    size_t off = sizeof(BwdFixed);
    SubSnap* sub_ckpt = reinterpret_cast<SubSnap*>(smem_raw + off);
    off += (size_t)n_sub * sizeof(SubSnap);
    SubSnap* local_snaps = reinterpret_cast<SubSnap*>(smem_raw + off);
    off += (size_t)4 * sizeof(SubSnap);
    StepTape* tape = reinterpret_cast<StepTape*>(smem_raw + off);
    off += (size_t)ckpt_stride * sizeof(StepTape);
    float* mu_gn_hist = (n_iters > 1) ? reinterpret_cast<float*>(smem_raw + off) : nullptr;

    for (int idx = tid; idx < 4 * 1024; idx += 128) d_B_schur_per_b[b * 4096 + idx] = 0.0f;
    for (int idx = tid; idx < 16 * 32; idx += 128) F.d_wq_loc[idx >> 5][idx & 31] = 0.0f;
    for (int idx = tid; idx < 16 * 8; idx += 128) F.d_wk_loc[idx >> 3][idx & 7] = 0.0f;
    for (int idx = tid; idx < 32 * 8; idx += 128) F.d_wv_loc[idx >> 3][idx & 7] = 0.0f;
    if (tid < 64) F.d_torus_loc[tid >> 4][tid & 15] = 0.0f;
    if (tid < 8) F.d_theta_q_loc[tid] = 0.0f;
    if (tid == 0) F.d_gamma_attn_loc = 0.0f;

    for (int idx = tid; idx < T * 32; idx += 128) {
        d_v_seq[b * T * 32 + idx] = 0.0f;
        d_v0_seq[b * T * 32 + idx] = 0.0f;
    }
    for (int idx = tid; idx < T * 8; idx += 128) {
        d_alpha[b * T * 8 + idx] = 0.0f;
        d_erase_logit[b * T * 8 + idx] = 0.0f;
        d_route_st[b * T * 8 + idx] = 0.0f;
        if (use_u1_sinks) d_c_cb[b * T * 8 + idx] = 0.0f;
    }
    for (int idx = tid; idx < T * 256; idx += 128) {
        d_p_anc[b * T * 256 + idx] = 0.0f;
        if (use_u1_sinks) d_p_cb[b * T * 256 + idx] = 0.0f;
    }
    if (use_bilinear) {
        for (int idx = tid; idx < T * 64; idx += 128) {
            d_phi[b * T * 64 + idx] = 0.0f;
            d_psi[b * T * 64 + idx] = 0.0f;
        }
    }
    if (has_beta) {
        for (int idx = tid; idx < T; idx += 128) d_beta[b * T + idx] = 0.0f;
    }

    if (tid < 64) {
        F.d_mu_slots[tid >> 3][tid & 7] = d_mu_slots_T[b * 64 + tid];
        F.d_g_bar[tid >> 3][tid & 7] = d_g_bar_T[b * 64 + tid];
    }
    for (int idx = tid; idx < 512; idx += 128) {
        int d = idx >> 6, rem = idx & 63, r = rem >> 3, c = rem & 7;
        int base = b * 512 + d * 64;
        F.d_lam_slots[d][r][c] = 0.5f * (d_lam_slots_T[base + r * 8 + c] + d_lam_slots_T[base + c * 8 + r]);
    }
    if (tid < 32) F.d_v_prev[tid] = d_v_last_out[b * 32 + tid] + d_v_prev_T[b * 32 + tid];
    for (int idx = tid; idx < 256; idx += 128) {
        F.d_jac_prev[idx >> 3][idx & 7] = d_jac_last_out[b * 256 + idx] + d_jac_prev_T[b * 256 + idx];
    }
    if (tid < 8) F.d_d_prev_st[tid] = d_d_prev_st_T[b * 8 + tid];

    int last_valid_t_global = last_valid_t_global_arr[b];
    __syncthreads();

    for (int ch = num_chunks - 1; ch >= 0; --ch) {
        int t_start = ch * ckpt_stride;
        int n_steps = T - t_start;
        if (n_steps > ckpt_stride) n_steps = ckpt_stride;

        // 1. Forward replay across chunk `ch`
        load_ckpt(&ckpt_buf[b * num_chunks + ch], F.u.r.rep, tid);
        __syncthreads();

        for (int s = 0; s < n_steps; ++s) {
            int t = t_start + s;
            int bt_idx = b * T + t;
            if ((s & 3) == 0) {
                int sb = s >> 2;
                if (tid < 64) {
                    sub_ckpt[sb].mu_slots[tid >> 3][tid & 7] = F.u.r.rep.mu_slots[tid >> 3][tid & 7];
                    sub_ckpt[sb].g_bar[tid >> 3][tid & 7] = F.u.r.rep.g_bar[tid >> 3][tid & 7];
                }
                for (int idx = tid; idx < 8 * 36; idx += 128) {
                    sub_ckpt[sb].lam_slots[idx / 36][idx % 36] = F.u.r.rep.lam_slots[idx / 36][idx % 36];
                }
            }

            if (tid < 32) tape[s].v_prev_in[tid] = F.u.r.rep.v_prev[tid];
            for (int idx = tid; idx < 256; idx += 128) {
                tape[s].jac_prev_in[idx >> 3][idx & 7] = F.u.r.rep.jac_prev[idx >> 3][idx & 7];
            }
            if (tid < 8) tape[s].d_prev_st_in[tid] = F.u.r.rep.d_prev_st[tid];
            int val = (valid_blk[bt_idx] != 0) ? 1 : 0;
            int cont = (val && F.u.r.rep.started) ? 1 : 0;
            if (tid == 0) {
                tape[s].started_in = F.u.r.rep.started;
                tape[s].cont = cont;
                tape[s].valid = val;
                tape[s].last_valid_t_in = F.u.r.rep.last_valid_t;
            }
            __syncthreads();
            if (!val) continue;

            if (cont) {
                eval_phase1_gn(
                    b, t, T, n_iters, use_u1_sinks, use_mid_xattn, use_vec_riccati, use_bilinear, control_mode,
                    has_beta, gamma_prior, damping,
                    v_seq, v0_seq, alpha, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta,
                    torus_theta, root_z, root_w, w_q, w_k, w_v, gamma_attn, theta_q,
                    F.u.r.rep.mu_slots, F.u.r.rep.lam_slots, F.u.r.rep.g_bar,
                    F.u.r.rep.v_prev, F.u.r.rep.jac_prev, F.u.r.rep.d_prev_st,
                    F.u.r.rep.last_valid_t,
                    F.lam_A, F.lam_B, F.lam_C, F.lam_L, F.lam_P, F.lam_D,
                    F.vec_a, F.vec_b, F.vec_c, F.vec_d, F.g_hat_tmp, F.g_bar_prev_tmp,
                    F.u.r.stage_x, F.xattn_kp, F.xattn_vp, F.xattn_qv, F.xattn_kb, F.xattn_aw,
                    &F.u.r.rep.g_bar[0][0],
                    (mu_gn_hist != nullptr) ? (mu_gn_hist + s * 32) : nullptr,
                    tid
                );
                if (tid < 8) tape[s].delta[tid] = F.vec_c[tid];
                if (tid < 36) {
                    int r, c; sym_rc(tid, r, c);
                    tape[s].lam_p_raw[tid] = F.lam_A[r][c];
                    tape[s].lam_p[tid]     = F.lam_B[r][c];
                    tape[s].lam_upd[tid]   = F.lam_C[r][c];
                }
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
            __syncthreads();

            if (warp == 0) {
                F.u.r.stage_x[0][lane] = v0_seq[bt_idx * 32 + lane];
                for (int c = 1; c <= 8; ++c) F.u.r.stage_x[c][lane] = 0.0f;
                __syncwarp(0xffffffffu);
                for (int k = 0; k < 8; ++k) {
                    if (k == 4 && use_mid_xattn) {
                        warp_xattn_fwd(
                            F.u.r.stage_x, F.u.r.rep.mu_slots, w_q, w_k, w_v, gamma_attn,
                            F.xattn_kp, F.xattn_vp, F.xattn_qv, F.xattn_kb, F.xattn_aw, lane
                        );
                    }
                    monoid_stage_fwd_one(
                        k, F.u.r.stage_x, F.mu_cur,
                        alpha + bt_idx * 8, erase_logit + bt_idx * 8, p_anc + bt_idx * 256,
                        use_u1_sinks ? (c_cb + bt_idx * 8) : nullptr,
                        use_u1_sinks ? (p_cb + bt_idx * 256) : nullptr,
                        use_bilinear ? (phi + bt_idx * 64) : nullptr,
                        use_bilinear ? (psi + bt_idx * 64) : nullptr,
                        has_beta ? beta[bt_idx] : 1.0f,
                        torus_theta, root_z, root_w, use_u1_sinks, use_bilinear, lane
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

            // Populate local_snaps[0..s1-s0-1] holding pre-step (mu_slots, lam_slots, g_bar)
            if (tid < 64) {
                local_snaps[0].mu_slots[tid >> 3][tid & 7] = sub_ckpt[sb].mu_slots[tid >> 3][tid & 7];
                local_snaps[0].g_bar[tid >> 3][tid & 7] = sub_ckpt[sb].g_bar[tid >> 3][tid & 7];
            }
            for (int idx = tid; idx < 8 * 36; idx += 128) {
                local_snaps[0].lam_slots[idx / 36][idx % 36] = sub_ckpt[sb].lam_slots[idx / 36][idx % 36];
            }
            __syncthreads();

            for (int ss = s0; ss < s1 - 1; ++ss) {
                int ls = ss - s0;
                if (!tape[ss].cont) {
                    if (tid < 64) {
                        local_snaps[ls + 1].mu_slots[tid >> 3][tid & 7] = local_snaps[ls].mu_slots[tid >> 3][tid & 7];
                        local_snaps[ls + 1].g_bar[tid >> 3][tid & 7] = local_snaps[ls].g_bar[tid >> 3][tid & 7];
                    }
                    for (int idx = tid; idx < 8 * 36; idx += 128) {
                        local_snaps[ls + 1].lam_slots[idx / 36][idx % 36] = local_snaps[ls].lam_slots[idx / 36][idx % 36];
                    }
                } else {
                    if (tid < 64) {
                        int d = tid >> 3, k = tid & 7;
                        local_snaps[ls + 1].mu_slots[d][k] = local_snaps[ls].mu_slots[d][k] + tape[ss].d_prev_st_in[d] * tape[ss].delta[k];
                    }
                    for (int idx = tid; idx < 8 * 36; idx += 128) {
                        int d = idx / 36, k = idx % 36;
                        local_snaps[ls + 1].lam_slots[d][k] = local_snaps[ls].lam_slots[d][k]
                            + tape[ss].d_prev_st_in[d] * (tape[ss].lam_upd[k] - tape[ss].lam_p_raw[k]);
                    }
                    if (control_mode) {
                        // Recompute g_hat for g_bar step
                        if (warp == 0) {
                            int t_ss = t_start + ss;
                            int bt_ss = b * T + t_ss;
                            if (lane < 8) {
                                float rg = 0.0f;
                                for (int d = 0; d < 32; ++d) rg = fmaf(tape[ss].jac_prev_in[d][lane], v_seq[bt_ss * 32 + d] - tape[ss].v_prev_in[d], rg);
                                F.vec_a[lane] = rg;
                                float gbp = 0.0f;
                                #pragma unroll
                                for (int sl = 0; sl < 8; ++sl) gbp = fmaf(tape[ss].d_prev_st_in[sl], local_snaps[ls].g_bar[sl][lane], gbp);
                                F.g_bar_prev_tmp[lane] = gbp;
                            }
                            float nsq = warp_sum32((lane < 8) ? (F.vec_a[lane] * F.vec_a[lane]) : 0.0f);
                            float nrm = sqrtf(nsq);
                            float denom = (nrm > 1e-6f) ? nrm : 1e-6f;
                            if (lane < 8) {
                                float gh = F.vec_a[lane] / denom;
                                float diff_g = 0.3f * (gh - F.g_bar_prev_tmp[lane]);
                                #pragma unroll
                                for (int sl = 0; sl < 8; ++sl) {
                                    local_snaps[ls + 1].g_bar[sl][lane] = local_snaps[ls].g_bar[sl][lane] + tape[ss].d_prev_st_in[sl] * diff_g;
                                }
                            }
                        }
                    } else {
                        if (tid < 64) local_snaps[ls + 1].g_bar[tid >> 3][tid & 7] = local_snaps[ls].g_bar[tid >> 3][tid & 7];
                    }
                }
                __syncthreads();
            }

            // Reverse loop over ss = s1 - 1 down to s0
            for (int s = s1 - 1; s >= s0; --s) {
                int ls = s - s0;
                int t = t_start + s;
                int bt_idx = b * T + t;
                if (!tape[s].valid) {
                    if (tid < 32) d_v_seq[bt_idx * 32 + tid] += d_v_hat_seq[bt_idx * 32 + tid];
                    __syncthreads();
                    continue;
                }

                // Compute mu_post = mu_slots_pre + (cont ? d_prev_st_in * delta : 0)
                if (tid < 64) {
                    int d = tid >> 3, k = tid & 7;
                    float add = tape[s].cont ? (tape[s].d_prev_st_in[d] * tape[s].delta[k]) : 0.0f;
                    F.mu_post[d][k] = local_snaps[ls].mu_slots[d][k] + add;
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

                // If t == last_valid_t_global, route lam_last -> lam_slots_post
                if (t == last_valid_t_global) {
                    if (tid < 64) {
                        int r = tid >> 3, c = tid & 7;
                        F.lam_A[r][c] = 0.5f * (d_lam_last_out[b * 64 + r * 8 + c] + d_lam_last_out[b * 64 + c * 8 + r]);
                    }
                    __syncthreads();
                    // d_r_t[d] += <d_lam_last, lam_slots_post[d]>
                    if (tid < 8) {
                        int d = tid;
                        float dot = 0.0f;
                        for (int r = 0; r < 8; ++r) {
                            for (int c = 0; c < 8; ++c) {
                                int si = sym_idx(r, c);
                                float lp = local_snaps[ls].lam_slots[d][si];
                                if (tape[s].cont) lp += tape[s].d_prev_st_in[d] * (tape[s].lam_upd[si] - tape[s].lam_p_raw[si]);
                                dot = fmaf(F.lam_A[r][c], lp, dot);
                            }
                        }
                        F.d_r_t[d] += dot;
                    }
                    for (int idx = tid; idx < 512; idx += 128) {
                        int d = idx >> 6, rem = idx & 63, r = rem >> 3, c = rem & 7;
                        F.d_lam_slots[d][r][c] += F.r_t[d] * F.lam_A[r][c];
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
                    const float* al_p = alpha + bt_idx * 8;
                    const float* el_p = erase_logit + bt_idx * 8;
                    const float* pa_p = p_anc + bt_idx * 256;
                    const float* ccb_p = use_u1_sinks ? (c_cb + bt_idx * 8) : nullptr;
                    const float* pcb_p = use_u1_sinks ? (p_cb + bt_idx * 256) : nullptr;
                    const float* phi_p = use_bilinear ? (phi + bt_idx * 64) : nullptr;
                    const float* psi_p = use_bilinear ? (psi + bt_idx * 64) : nullptr;
                    float bt = has_beta ? beta[bt_idx] : 1.0f;

                    F.u.m.stage_x[0][0][lane] = v0_seq[bt_idx * 32 + lane];
                    for (int c = 1; c <= 8; ++c) F.u.m.stage_x[0][c][lane] = 0.0f;
                    __syncwarp(0xffffffffu);

                    for (int k = 0; k < 8; ++k) {
                        if (k == 4 && use_mid_xattn) {
                            for (int c = 0; c < 9; ++c) F.u.m.stage_x[8][c][lane] = F.u.m.stage_x[4][c][lane];
                            __syncwarp(0xffffffffu);
                            warp_xattn_fwd(
                                F.u.m.stage_x[8], F.mu_post, w_q, w_k, w_v, gamma_attn,
                                F.xattn_kp, F.xattn_vp, F.xattn_qv, F.xattn_kb, F.xattn_aw, lane
                            );
                            for (int c = 0; c < 9; ++c) F.u.m.scr_x[c][lane] = F.u.m.stage_x[8][c][lane];
                        } else {
                            for (int c = 0; c < 9; ++c) F.u.m.scr_x[c][lane] = F.u.m.stage_x[k][c][lane];
                        }
                        __syncwarp(0xffffffffu);
                        monoid_stage_fwd_one(
                            k, F.u.m.scr_x, F.mu_cur, al_p, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
                            torus_theta, root_z, root_w, use_u1_sinks, use_bilinear, lane
                        );
                        if (k < 7) {
                            for (int c = 0; c < 9; ++c) F.u.m.stage_x[k + 1][c][lane] = F.u.m.scr_x[c][lane];
                            __syncwarp(0xffffffffu);
                        }
                    }

                    float* dal_p = d_alpha + bt_idx * 8;
                    float* del_p = d_erase_logit + bt_idx * 8;
                    float* dpa_p = d_p_anc + bt_idx * 256;
                    float* dccb_p = use_u1_sinks ? (d_c_cb + bt_idx * 8) : nullptr;
                    float* dpcb_p = use_u1_sinks ? (d_p_cb + bt_idx * 256) : nullptr;
                    float* dphi_p = use_bilinear ? (d_phi + bt_idx * 64) : nullptr;
                    float* dpsi_p = use_bilinear ? (d_psi + bt_idx * 64) : nullptr;
                    float* dB_p = d_B_schur_per_b + b * 4096;

                    for (int k = 7; k >= 0; --k) {
                        const float (*xin)[32] = (k == 4 && use_mid_xattn) ? F.u.m.stage_x[8] : F.u.m.stage_x[k];
                        monoid_stage_bwd_one(
                            k, xin, F.u.m.d_x, F.u.m.scr_x, F.mu_cur, al_p, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
                            torus_theta, root_z, root_w, use_u1_sinks, use_bilinear,
                            F.d_mu_cur, dal_p, del_p, dpa_p, dccb_p, dpcb_p, dphi_p, dpsi_p, F.d_beta_tmp,
                            F.d_torus_loc, dB_p, lane
                        );
                        if (k == 4 && use_mid_xattn) {
                            warp_xattn_bwd(
                                F.u.m.stage_x[4], F.u.m.d_x, F.mu_post, w_q, w_k, w_v, gamma_attn,
                                F.d_mu_slots, F.d_wq_loc, F.d_wk_loc, F.d_wv_loc, F.d_gamma_attn_loc,
                                F.xattn_kp, F.xattn_vp, F.xattn_qv, F.xattn_kb, F.xattn_aw,
                                F.xattn_dk, F.xattn_dv, F.xattn_dq, F.xattn_dkb, F.xattn_dw, F.xattn_ds, lane
                            );
                        }
                    }
                    d_v0_seq[bt_idx * 32 + lane] += F.u.m.d_x[0][lane];
                    if (has_beta && lane == 0) d_beta[bt_idx] += F.d_beta_tmp;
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

                // Phase 1 backward (if cont)
                if (!tape[s].cont) continue;

                float beta_t = has_beta ? beta[bt_idx] : 1.0f;
                if (tid == 0) F.d_beta_tmp = 0.0f;

                // 1a. Unroll slots update
                if (tid < 8) {
                    float dd = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) dd = fmaf(tape[s].d_prev_st_in[d], F.d_mu_slots[d][tid], dd);
                    F.vec_a[tid] = dd; // d_delta_tot
                }
                if (tid < 64) {
                    int r = tid >> 3, c = tid & 7;
                    float dl = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) dl = fmaf(tape[s].d_prev_st_in[d], F.d_lam_slots[d][r][c], dl);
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
                    for (int k = 0; k < 8; ++k) add_d = fmaf(F.d_mu_slots[d][k], tape[s].delta[k], add_d);
                    for (int r = 0; r < 8; ++r) {
                        for (int c = 0; c < 8; ++c) {
                            int si = sym_idx(r, c);
                            add_d = fmaf(F.d_lam_slots[d][r][c], tape[s].lam_upd[si] - tape[s].lam_p_raw[si], add_d);
                        }
                    }
                    F.d_d_prev_st[d] += add_d;
                }
                __syncthreads();
                for (int idx = tid; idx < 512; idx += 128) {
                    int d = idx >> 6, rem = idx & 63, r = rem >> 3, c = rem & 7;
                    F.d_lam_slots[d][r][c] += tape[s].d_prev_st_in[d] * F.lam_C[r][c];
                }
                __syncthreads();

                // F.lam_B holds d_lam_upd (sym), F.lam_C holds d_lam_p_raw_total (currently = -d_lam_upd),
                // F.vec_a holds d_delta_tot.
                int eff_iters = (tape[s].last_valid_t_in >= 0) ? n_iters : 1;
                if (eff_iters == 1) {
                    // Load lam_upd into lam_A, add damping*I into lam_P, chol8
                    if (tid < 64) {
                        int r = tid >> 3, c = tid & 7;
                        float lu = tape[s].lam_upd[sym_idx(r, c)];
                        F.lam_A[r][c] = lu;
                        F.lam_P[r][c] = lu + ((r == c) ? damping : 0.0f);
                    }
                    __syncthreads();
                    if (warp == 0) {
                        warp_chol8(F.lam_P, F.lam_L, lane);
                        warp_chol8_solve_vec(F.lam_L, F.vec_a, F.vec_b, lane); // vec_b = d_jtr
                    }
                    __syncthreads();
                    // d_lam_p = d_lam_upd - 0.5 * (d_jtr * delta^T + delta * d_jtr^T) -> store in lam_D
                    if (tid < 64) {
                        int r = tid >> 3, c = tid & 7;
                        float dH = -0.5f * (F.vec_b[r] * tape[s].delta[c] + tape[s].delta[r] * F.vec_b[c]);
                        F.lam_D[r][c] = F.lam_B[r][c] + dH; // d_lam_p AND d_jtj!
                    }
                    __syncthreads();

                    // d_beta_t from jtr & jtj
                    if (warp == 0) {
                        float db_l = 0.0f;
                        if (lane < 8) {
                            float s_jtr = 0.0f;
                            for (int d = 0; d < 32; ++d) s_jtr = fmaf(tape[s].jac_prev_in[d][lane], v_seq[bt_idx * 32 + d] - tape[s].v_prev_in[d], s_jtr);
                            db_l += F.vec_b[lane] * s_jtr;
                        }
                        float db_jtj = 0.0f;
                        for (int r = 0; r < 8; ++r) {
                            for (int c = 0; c < 8; ++c) {
                                float jp = tape[s].jac_prev_in[lane][r] * tape[s].jac_prev_in[lane][c];
                                db_jtj = fmaf(F.lam_D[r][c], jp, db_jtj);
                            }
                        }
                        float db_s = warp_sum32(((lane < 8) ? db_l : 0.0f) + db_jtj);
                        if (lane == 0) F.d_beta_tmp += db_s;
                    }
                    if (tid < 32) {
                        float derr = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) derr = fmaf(tape[s].jac_prev_in[tid][k], F.vec_b[k], derr);
                        derr *= beta_t;
                        d_v_seq[bt_idx * 32 + tid] += derr;
                        F.d_v_prev[tid] -= derr;
                    }
                    for (int idx = tid; idx < 256; idx += 128) {
                        int d = idx >> 3, k = idx & 7;
                        float err_d = v_seq[bt_idx * 32 + d] - tape[s].v_prev_in[d];
                        float dj = beta_t * err_d * F.vec_b[k];
                        float acc = 0.0f;
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) acc = fmaf(tape[s].jac_prev_in[d][l], F.lam_D[l][k], acc);
                        F.d_jac_prev[d][k] += dj + 2.0f * beta_t * acc;
                    }
                    __syncthreads();
                } else {
                    // n_iters == 3 backward
                    // F.vec_a = d_mu_gn, F.vec_b = d_mu_pr, F.lam_D = d_lam_p, F.lam_B = d_jtj_f
                    if (tid < 8) F.vec_b[tid] = -F.vec_a[tid];
                    if (tid < 64) {
                        int r = tid >> 3, c = tid & 7;
                        F.lam_D[r][c] = F.lam_B[r][c];
                    }
                    __syncthreads();

                    int bp_idx = b * T + tape[s].last_valid_t_in;
                    // Recompute final monoid at mu_gn[eff_iters] -> F.u.m.stage_x[0] (jp_f in scr_x / lam_A?)
                    // Wait: monoid_bwd_helper_step takes d_vp_in[32], d_jp_in[32][8]!
                    // First compute jp_f to get d_jp_f!
                    if (warp == 0) {
                        F.u.m.stage_x[0][0][lane] = v0_seq[bp_idx * 32 + lane];
                        for (int c = 1; c <= 8; ++c) F.u.m.stage_x[0][c][lane] = 0.0f;
                        __syncwarp(0xffffffffu);
                        for (int k = 0; k < 8; ++k) {
                            if (k == 4 && use_mid_xattn) {
                                warp_xattn_fwd(
                                    F.u.m.stage_x[0], local_snaps[ls].mu_slots, w_q, w_k, w_v, gamma_attn,
                                    F.xattn_kp, F.xattn_vp, F.xattn_qv, F.xattn_kb, F.xattn_aw, lane
                                );
                            }
                            monoid_stage_fwd_one(
                                k, F.u.m.stage_x[0], mu_gn_hist + (s * 32 + eff_iters * 8),
                                alpha + bp_idx * 8, erase_logit + bp_idx * 8, p_anc + bp_idx * 256,
                                use_u1_sinks ? (c_cb + bp_idx * 8) : nullptr,
                                use_u1_sinks ? (p_cb + bp_idx * 256) : nullptr,
                                use_bilinear ? (phi + bp_idx * 64) : nullptr,
                                use_bilinear ? (psi + bp_idx * 64) : nullptr,
                                has_beta ? beta[bp_idx] : 1.0f,
                                torus_theta, root_z, root_w, use_u1_sinks, use_bilinear, lane
                            );
                        }
                        // Compute d_beta_t and d_jp_f in F.u.m.d_x[1..8] (wait: copy to scr_x so helper doesn't overwrite!)
                        float db_jtj = 0.0f;
                        for (int r = 0; r < 8; ++r) {
                            for (int c = 0; c < 8; ++c) {
                                db_jtj = fmaf(F.lam_B[r][c], F.u.m.stage_x[0][1 + r][lane] * F.u.m.stage_x[0][1 + c][lane], db_jtj);
                            }
                        }
                        float db_s = warp_sum32(db_jtj);
                        if (lane == 0) F.d_beta_tmp += db_s;
                    }
                    __syncthreads();
                    // Form d_vp_f (=0) in d_v_hat_tmp (use xattn_vp[0]) and d_jp_f in xattn_vp[1..8]? No, use F.u.m.stage_x[1][1..8]?
                    // Actually F.u.m.stage_x[0..8] is overwritten inside monoid_bwd_helper_step!
                    // Put d_vp_in in F.xattn_vp[0] and d_jp_in[d][c] in ... wait: F.u.m.stage_x[0] holds jp_f!
                    // Copy d_jp_f directly into F.u.m.stage_x[8][1..8]? No, stage_x[8] IS used if use_mid_xattn!
                    // Use tape? No, tape is read-only. Notice we don't touch F.d_v_prev/F.d_jac_prev until it==0!
                    // Wait: F.d_v_prev and F.d_jac_prev ALREADY hold grads from later steps! Don't overwrite them!
                    // We can use F.xattn_vp (8*32 = 256 floats!) to hold d_jp_in[8][32] and ... wait xattn_vp is overwritten by warp_xattn_fwd inside helper!
                    // Wait: F.u.m.d_x[0..8] is ONLY written at the start of bwd inside helper, AFTER forward stages 0..7!
                    // Look at monoid_bwd_helper_step:
                    // Before bwd, helper copies `d_vp_in` and `d_jp_in` into `F.u.m.d_x`!
                    // If caller writes `d_vp_in` and `d_jp_in` directly into `F.u.m.d_x[0..8]` BEFORE calling helper, helper doesn't touch `F.u.m.d_x` during forward stages 0..7!!
                    // CHECK THAT! Yes!! `monoid_stage_fwd_one` and `warp_xattn_fwd` ONLY touch `F.u.m.stage_x` and `F.u.m.scr_x` and `F.xattn_*`, NEVER `F.u.m.d_x`!
                    if (warp == 0) {
                        F.u.m.d_x[0][lane] = 0.0f;
                        for (int k = 0; k < 8; ++k) {
                            float acc = 0.0f;
                            #pragma unroll
                            for (int l = 0; l < 8; ++l) acc = fmaf(F.u.m.stage_x[0][1 + l][lane], F.lam_B[l][k], acc);
                            F.u.m.d_x[1 + k][lane] = 2.0f * beta_t * acc;
                        }
                    }
                    __syncthreads();
                    // Now run helper without overwriting d_x! (Inline modified helper call using F.u.m.d_x directly)
                    if (tid < 8) F.vec_c[tid] = 0.0f;
                    if (tid == 0) F.d_beta_tmp = F.d_beta_tmp; // preserve
                    __syncthreads();
                    if (warp == 0) {
                        const float* al_p = alpha + bp_idx * 8;
                        const float* el_p = erase_logit + bp_idx * 8;
                        const float* pa_p = p_anc + bp_idx * 256;
                        const float* ccb_p = use_u1_sinks ? (c_cb + bp_idx * 8) : nullptr;
                        const float* pcb_p = use_u1_sinks ? (p_cb + bp_idx * 256) : nullptr;
                        const float* phi_p = use_bilinear ? (phi + bp_idx * 64) : nullptr;
                        const float* psi_p = use_bilinear ? (psi + bp_idx * 64) : nullptr;
                        float bt_p = has_beta ? beta[bp_idx] : 1.0f;
                        float d_bt_p = 0.0f;

                        F.u.m.stage_x[0][0][lane] = v0_seq[bp_idx * 32 + lane];
                        for (int c = 1; c <= 8; ++c) F.u.m.stage_x[0][c][lane] = 0.0f;
                        __syncwarp(0xffffffffu);
                        for (int k = 0; k < 8; ++k) {
                            if (k == 4 && use_mid_xattn) {
                                for (int c = 0; c < 9; ++c) F.u.m.stage_x[8][c][lane] = F.u.m.stage_x[4][c][lane];
                                __syncwarp(0xffffffffu);
                                warp_xattn_fwd(
                                    F.u.m.stage_x[8], local_snaps[ls].mu_slots, w_q, w_k, w_v, gamma_attn,
                                    F.xattn_kp, F.xattn_vp, F.xattn_qv, F.xattn_kb, F.xattn_aw, lane
                                );
                                for (int c = 0; c < 9; ++c) F.u.m.scr_x[c][lane] = F.u.m.stage_x[8][c][lane];
                            } else {
                                for (int c = 0; c < 9; ++c) F.u.m.scr_x[c][lane] = F.u.m.stage_x[k][c][lane];
                            }
                            __syncwarp(0xffffffffu);
                            monoid_stage_fwd_one(
                                k, F.u.m.scr_x, mu_gn_hist + (s * 32 + eff_iters * 8),
                                al_p, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt_p,
                                torus_theta, root_z, root_w, use_u1_sinks, use_bilinear, lane
                            );
                            if (k < 7) {
                                for (int c = 0; c < 9; ++c) F.u.m.stage_x[k + 1][c][lane] = F.u.m.scr_x[c][lane];
                                __syncwarp(0xffffffffu);
                            }
                        }
                        float* dal_p = d_alpha + bp_idx * 8;
                        float* del_p = d_erase_logit + bp_idx * 8;
                        float* dpa_p = d_p_anc + bp_idx * 256;
                        float* dccb_p = use_u1_sinks ? (d_c_cb + bp_idx * 8) : nullptr;
                        float* dpcb_p = use_u1_sinks ? (d_p_cb + bp_idx * 256) : nullptr;
                        float* dphi_p = use_bilinear ? (d_phi + bp_idx * 64) : nullptr;
                        float* dpsi_p = use_bilinear ? (d_psi + bp_idx * 64) : nullptr;
                        float* dB_p = d_B_schur_per_b + b * 4096;
                        for (int k = 7; k >= 0; --k) {
                            const float (*xin)[32] = (k == 4 && use_mid_xattn) ? F.u.m.stage_x[8] : F.u.m.stage_x[k];
                            monoid_stage_bwd_one(
                                k, xin, F.u.m.d_x, F.u.m.scr_x, mu_gn_hist + (s * 32 + eff_iters * 8),
                                al_p, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt_p,
                                torus_theta, root_z, root_w, use_u1_sinks, use_bilinear,
                                F.vec_c, dal_p, del_p, dpa_p, dccb_p, dpcb_p, dphi_p, dpsi_p, d_bt_p,
                                F.d_torus_loc, dB_p, lane
                            );
                            if (k == 4 && use_mid_xattn) {
                                warp_xattn_bwd(
                                    F.u.m.stage_x[4], F.u.m.d_x, local_snaps[ls].mu_slots, w_q, w_k, w_v, gamma_attn,
                                    F.d_mu_slots, F.d_wq_loc, F.d_wk_loc, F.d_wv_loc, F.d_gamma_attn_loc,
                                    F.xattn_kp, F.xattn_vp, F.xattn_qv, F.xattn_kb, F.xattn_aw,
                                    F.xattn_dk, F.xattn_dv, F.xattn_dq, F.xattn_dkb, F.xattn_dw, F.xattn_ds, lane
                                );
                            }
                        }
                        d_v0_seq[bp_idx * 32 + lane] += F.u.m.d_x[0][lane];
                        if (has_beta && lane == 0) d_beta[bp_idx] += d_bt_p;
                    }
                    __syncthreads();
                    if (tid < 8) F.vec_a[tid] += F.vec_c[tid];
                    __syncthreads();

                    // Loop it = eff_iters - 1 down to 0
                    for (int it = eff_iters - 1; it >= 0; --it) {
                        const float* mu_it = mu_gn_hist + (s * 32 + it * 8);
                        const float* mu_next = mu_gn_hist + (s * 32 + (it + 1) * 8);
                        if (it == 0) {
                            if (tid < 32) F.u.m.stage_x[0][0][tid] = tape[s].v_prev_in[tid];
                            for (int idx = tid; idx < 256; idx += 128) F.u.m.stage_x[0][1 + (idx & 7)][idx >> 3] = tape[s].jac_prev_in[idx >> 3][idx & 7];
                        } else {
                            if (warp == 0) {
                                F.u.m.stage_x[0][0][lane] = v0_seq[bp_idx * 32 + lane];
                                for (int c = 1; c <= 8; ++c) F.u.m.stage_x[0][c][lane] = 0.0f;
                                __syncwarp(0xffffffffu);
                                for (int k = 0; k < 8; ++k) {
                                    if (k == 4 && use_mid_xattn) {
                                        warp_xattn_fwd(
                                            F.u.m.stage_x[0], local_snaps[ls].mu_slots, w_q, w_k, w_v, gamma_attn,
                                            F.xattn_kp, F.xattn_vp, F.xattn_qv, F.xattn_kb, F.xattn_aw, lane
                                        );
                                    }
                                    monoid_stage_fwd_one(
                                        k, F.u.m.stage_x[0], mu_it,
                                        alpha + bp_idx * 8, erase_logit + bp_idx * 8, p_anc + bp_idx * 256,
                                        use_u1_sinks ? (c_cb + bp_idx * 8) : nullptr,
                                        use_u1_sinks ? (p_cb + bp_idx * 256) : nullptr,
                                        use_bilinear ? (phi + bp_idx * 64) : nullptr,
                                        use_bilinear ? (psi + bp_idx * 64) : nullptr,
                                        has_beta ? beta[bp_idx] : 1.0f,
                                        torus_theta, root_z, root_w, use_u1_sinks, use_bilinear, lane
                                    );
                                }
                            }
                        }
                        __syncthreads();
                        if (tid < 64) {
                            int r = tid >> 3, c = tid & 7;
                            float s_jj = 0.0f;
                            for (int d = 0; d < 32; ++d) s_jj = fmaf(F.u.m.stage_x[0][1 + r][d], F.u.m.stage_x[0][1 + c][d], s_jj);
                            F.lam_P[r][c] = tape[s].lam_p[sym_idx(r, c)] + beta_t * s_jj + ((r == c) ? damping : 0.0f);
                        }
                        __syncthreads();
                        if (warp == 0) {
                            warp_chol8(F.lam_P, F.lam_L, lane);
                            warp_chol8_solve_vec(F.lam_L, F.vec_a, F.vec_c, lane); // vec_c = d_rhs_it
                        }
                        __syncthreads();

                        if (tid < 8) {
                            float delta_it = mu_next[tid] - mu_it[tid];
                            F.vec_d[tid] = delta_it;
                        }
                        __syncthreads();
                        if (tid < 64) {
                            int r = tid >> 3, c = tid & 7;
                            float dH = -0.5f * (F.vec_c[r] * F.vec_d[c] + F.vec_d[r] * F.vec_c[c]);
                            F.lam_A[r][c] = dH; // d_H_it = d_jtj_it
                            float diff_r = mu_it[r] - mu_gn_hist[s * 32 + r];
                            float diff_c = mu_it[c] - mu_gn_hist[s * 32 + c];
                            float d_lp_rhs = -0.5f * (F.vec_c[r] * diff_c + diff_r * F.vec_c[c]);
                            F.lam_D[r][c] += dH + d_lp_rhs;
                        }
                        if (tid < 8) {
                            float lp_dr = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) lp_dr = fmaf(tape[s].lam_p[sym_idx(tid, j)], F.vec_c[j], lp_dr);
                            F.vec_a[tid] -= lp_dr;
                            F.vec_b[tid] += lp_dr;
                        }
                        __syncthreads();

                        if (warp == 0) {
                            float db_l = 0.0f;
                            if (lane < 8) {
                                float s_jtr = 0.0f;
                                for (int d = 0; d < 32; ++d) s_jtr = fmaf(F.u.m.stage_x[0][1 + lane][d], v_seq[bt_idx * 32 + d] - F.u.m.stage_x[0][0][lane == lane ? d : d], s_jtr);
                                db_l += F.vec_c[lane] * s_jtr;
                            }
                            float db_jtj = 0.0f;
                            for (int r = 0; r < 8; ++r) {
                                for (int c = 0; c < 8; ++c) {
                                    db_jtj = fmaf(F.lam_A[r][c], F.u.m.stage_x[0][1 + r][lane] * F.u.m.stage_x[0][1 + c][lane], db_jtj);
                                }
                            }
                            float db_s = warp_sum32(((lane < 8) ? db_l : 0.0f) + db_jtj);
                            if (lane == 0) F.d_beta_tmp += db_s;

                            float derr = 0.0f;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) derr = fmaf(F.u.m.stage_x[0][1 + k][lane], F.vec_c[k], derr);
                            derr *= beta_t;
                            d_v_seq[bt_idx * 32 + lane] += derr;

                            float err_d = v_seq[bt_idx * 32 + lane] - F.u.m.stage_x[0][0][lane];
                            F.u.m.d_x[0][lane] = -derr;
                            for (int k = 0; k < 8; ++k) {
                                float acc = 0.0f;
                                #pragma unroll
                                for (int l = 0; l < 8; ++l) acc = fmaf(F.u.m.stage_x[0][1 + l][lane], F.lam_A[l][k], acc);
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
                                const float* al_p = alpha + bp_idx * 8;
                                const float* el_p = erase_logit + bp_idx * 8;
                                const float* pa_p = p_anc + bp_idx * 256;
                                const float* ccb_p = use_u1_sinks ? (c_cb + bp_idx * 8) : nullptr;
                                const float* pcb_p = use_u1_sinks ? (p_cb + bp_idx * 256) : nullptr;
                                const float* phi_p = use_bilinear ? (phi + bp_idx * 64) : nullptr;
                                const float* psi_p = use_bilinear ? (psi + bp_idx * 64) : nullptr;
                                float bt_p = has_beta ? beta[bp_idx] : 1.0f;
                                float d_bt_p = 0.0f;

                                F.u.m.stage_x[0][0][lane] = v0_seq[bp_idx * 32 + lane];
                                for (int c = 1; c <= 8; ++c) F.u.m.stage_x[0][c][lane] = 0.0f;
                                __syncwarp(0xffffffffu);
                                for (int k = 0; k < 8; ++k) {
                                    if (k == 4 && use_mid_xattn) {
                                        for (int c = 0; c < 9; ++c) F.u.m.stage_x[8][c][lane] = F.u.m.stage_x[4][c][lane];
                                        __syncwarp(0xffffffffu);
                                        warp_xattn_fwd(
                                            F.u.m.stage_x[8], local_snaps[ls].mu_slots, w_q, w_k, w_v, gamma_attn,
                                            F.xattn_kp, F.xattn_vp, F.xattn_qv, F.xattn_kb, F.xattn_aw, lane
                                        );
                                        for (int c = 0; c < 9; ++c) F.u.m.scr_x[c][lane] = F.u.m.stage_x[8][c][lane];
                                    } else {
                                        for (int c = 0; c < 9; ++c) F.u.m.scr_x[c][lane] = F.u.m.stage_x[k][c][lane];
                                    }
                                    __syncwarp(0xffffffffu);
                                    monoid_stage_fwd_one(
                                        k, F.u.m.scr_x, mu_it, al_p, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt_p,
                                        torus_theta, root_z, root_w, use_u1_sinks, use_bilinear, lane
                                    );
                                    if (k < 7) {
                                        for (int c = 0; c < 9; ++c) F.u.m.stage_x[k + 1][c][lane] = F.u.m.scr_x[c][lane];
                                        __syncwarp(0xffffffffu);
                                    }
                                }
                                float* dal_p = d_alpha + bp_idx * 8;
                                float* del_p = d_erase_logit + bp_idx * 8;
                                float* dpa_p = d_p_anc + bp_idx * 256;
                                float* dccb_p = use_u1_sinks ? (d_c_cb + bp_idx * 8) : nullptr;
                                float* dpcb_p = use_u1_sinks ? (d_p_cb + bp_idx * 256) : nullptr;
                                float* dphi_p = use_bilinear ? (d_phi + bp_idx * 64) : nullptr;
                                float* dpsi_p = use_bilinear ? (d_psi + bp_idx * 64) : nullptr;
                                float* dB_p = d_B_schur_per_b + b * 4096;
                                for (int k = 7; k >= 0; --k) {
                                    const float (*xin)[32] = (k == 4 && use_mid_xattn) ? F.u.m.stage_x[8] : F.u.m.stage_x[k];
                                    monoid_stage_bwd_one(
                                        k, xin, F.u.m.d_x, F.u.m.scr_x, mu_it, al_p, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt_p,
                                        torus_theta, root_z, root_w, use_u1_sinks, use_bilinear,
                                        F.vec_d, dal_p, del_p, dpa_p, dccb_p, dpcb_p, dphi_p, dpsi_p, d_bt_p,
                                        F.d_torus_loc, dB_p, lane
                                    );
                                    if (k == 4 && use_mid_xattn) {
                                        warp_xattn_bwd(
                                            F.u.m.stage_x[4], F.u.m.d_x, local_snaps[ls].mu_slots, w_q, w_k, w_v, gamma_attn,
                                            F.d_mu_slots, F.d_wq_loc, F.d_wk_loc, F.d_wv_loc, F.d_gamma_attn_loc,
                                            F.xattn_kp, F.xattn_vp, F.xattn_qv, F.xattn_kb, F.xattn_aw,
                                            F.xattn_dk, F.xattn_dv, F.xattn_dq, F.xattn_dkb, F.xattn_dw, F.xattn_ds, lane
                                        );
                                    }
                                }
                                d_v0_seq[bp_idx * 32 + lane] += F.u.m.d_x[0][lane];
                                if (has_beta && lane == 0) d_beta[bp_idx] += d_bt_p;
                            }
                            __syncthreads();
                            if (tid < 8) F.vec_a[tid] += F.vec_d[tid];
                            __syncthreads();
                        }
                    }

                    // Propagate d_mu_pr = (F.vec_b + F.vec_a) into mu_slots_pre & d_prev_st_in
                    if (tid < 8) {
                        int d = tid;
                        float dot = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) dot = fmaf(F.vec_b[k] + F.vec_a[k], local_snaps[ls].mu_slots[d][k], dot);
                        F.d_d_prev_st[d] += dot;
                    }
                    if (tid < 64) {
                        int d = tid >> 3, k = tid & 7;
                        F.d_mu_slots[d][k] += tape[s].d_prev_st_in[d] * (F.vec_b[k] + F.vec_a[k]);
                    }
                    __syncthreads();
                }

                // 1c. Backprop d_lam_p (F.lam_D) through control_mode / Riccati / raw
                if (control_mode) {
                    if (warp == 0) {
                        if (lane < 8) {
                            float rg = 0.0f;
                            for (int d = 0; d < 32; ++d) rg = fmaf(tape[s].jac_prev_in[d][lane], v_seq[bt_idx * 32 + d] - tape[s].v_prev_in[d], rg);
                            F.vec_a[lane] = rg; // raw_g
                            float gbp = 0.0f;
                            #pragma unroll
                            for (int sl = 0; sl < 8; ++sl) gbp = fmaf(tape[s].d_prev_st_in[sl], local_snaps[ls].g_bar[sl][lane], gbp);
                            F.g_bar_prev_tmp[lane] = gbp;
                        }
                        float nsq = warp_sum32((lane < 8) ? (F.vec_a[lane] * F.vec_a[lane]) : 0.0f);
                        float nrm = sqrtf(nsq);
                        float denom = (nrm > 1e-6f) ? nrm : 1e-6f;
                        if (lane < 8) F.g_hat_tmp[lane] = F.vec_a[lane] / denom;
                        float cos_g = warp_sum32((lane < 8) ? (F.g_bar_prev_tmp[lane] * F.g_hat_tmp[lane]) : 0.0f);
                        float diff = cos_g - 0.35f;
                        float lam_coh = (diff > 0.0f) ? expf(-2.5f * diff) : 1.0f;

                        // Symmetrize d_lam_p into F.lam_A
                        if (lane < 8) {
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) F.lam_A[lane][j] = 0.5f * (F.lam_D[lane][j] + F.lam_D[j][lane]);
                        }
                        __syncwarp(0xffffffffu);
                        // d_lam_coh = sum_{r,c} d_lam_p_sym[r,c] * (lam_p_raw[r,c] - g_eye[r,c])
                        float d_lcoh_row = 0.0f;
                        if (lane < 8) {
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                float ge = (lane == j) ? gamma_prior : 0.0f;
                                float lpr = tape[s].lam_p_raw[sym_idx(lane, j)];
                                d_lcoh_row = fmaf(F.lam_A[lane][j], lpr - ge, d_lcoh_row);
                                F.lam_B[lane][j] = lam_coh * F.lam_A[lane][j]; // d_lam_p_raw_from_lam_p
                            }
                        }
                        float d_lam_coh = warp_sum32((lane < 8) ? d_lcoh_row : 0.0f);
                        float d_cos_g = (diff > 0.0f) ? (-2.5f * lam_coh * d_lam_coh) : 0.0f;

                        if (lane < 8) {
                            float d_dg = 0.0f;
                            #pragma unroll
                            for (int d = 0; d < 8; ++d) d_dg = fmaf(tape[s].d_prev_st_in[d], F.d_g_bar[d][lane], d_dg);
                            F.vec_b[lane] = d_cos_g * F.g_bar_prev_tmp[lane] + 0.3f * d_dg; // d_g_hat
                            F.vec_c[lane] = d_cos_g * F.g_hat_tmp[lane] - 0.3f * d_dg;    // d_g_bar_prev
                        }
                        // d_d_prev_st from g_bar update & g_bar_prev
                        if (lane < 8) {
                            int d = lane;
                            float add_d = 0.0f;
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) {
                                add_d = fmaf(F.d_g_bar[d][k], 0.3f * (F.g_hat_tmp[k] - F.g_bar_prev_tmp[k]), add_d);
                                add_d = fmaf(F.vec_c[k], local_snaps[ls].g_bar[d][k], add_d);
                            }
                            F.d_d_prev_st[d] += add_d;
                        }
                        // F.normalize backward -> vec_d = d_raw_g
                        float dot_gh = warp_sum32((lane < 8) ? (F.g_hat_tmp[lane] * F.vec_b[lane]) : 0.0f);
                        if (lane < 8) {
                            F.vec_d[lane] = (nrm > 1e-6f) ? ((F.vec_b[lane] - F.g_hat_tmp[lane] * dot_gh) / nrm) : (F.vec_b[lane] / 1e-6f);
                        }
                    }
                    __syncthreads();
                    if (tid < 64) {
                        int d = tid >> 3, k = tid & 7;
                        F.d_g_bar[d][k] += tape[s].d_prev_st_in[d] * F.vec_c[k];
                    }
                    if (tid < 32) {
                        float derr = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) derr = fmaf(tape[s].jac_prev_in[tid][k], F.vec_d[k], derr);
                        d_v_seq[bt_idx * 32 + tid] += derr;
                        F.d_v_prev[tid] -= derr;
                    }
                    for (int idx = tid; idx < 256; idx += 128) {
                        int d = idx >> 3, k = idx & 7;
                        F.d_jac_prev[d][k] += (v_seq[bt_idx * 32 + d] - tape[s].v_prev_in[d]) * F.vec_d[k];
                    }
                    __syncthreads();
                } else if (use_vec_riccati) {
                    if (tid < 64) {
                        int r = tid >> 3, c = tid & 7;
                        int si = sym_idx(r, c);
                        F.lam_A[r][c] = tape[s].lam_p_raw[si];
                        F.lam_P[r][c] = tape[s].lam_p[si];
                    }
                    __syncthreads();
                    if (warp == 0) {
                        warp_riccati_bwd(
                            F.lam_A, F.lam_P, F.lam_D, theta_q, beta_t,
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
                //     and d_lam_p_raw_total (F.lam_B + F.lam_C) * lam_slots_pre into F.d_d_prev_st
                for (int idx = tid; idx < 512; idx += 128) {
                    int d = idx >> 6, rem = idx & 63, r = rem >> 3, c = rem & 7;
                    F.d_lam_slots[d][r][c] += tape[s].d_prev_st_in[d] * F.lam_B[r][c];
                }
                if (tid < 8) {
                    int d = tid;
                    float dot = 0.0f;
                    for (int r = 0; r < 8; ++r) {
                        for (int c = 0; c < 8; ++c) {
                            float tot = F.lam_B[r][c] + F.lam_C[r][c];
                            dot = fmaf(tot, local_snaps[ls].lam_slots[d][sym_idx(r, c)], dot);
                        }
                    }
                    F.d_d_prev_st[d] += dot;
                }
                __syncthreads();
            }
        }
    }

    // Write initial state grads & per-stream param grads
    if (has_init_state) {
        if (tid < 64) {
            d_mu_slots_0[b * 64 + tid] = F.d_mu_slots[tid >> 3][tid & 7];
            d_g_bar_0[b * 64 + tid] = F.d_g_bar[tid >> 3][tid & 7];
        }
        for (int idx = tid; idx < 512; idx += 128) {
            int d = idx >> 6, rem = idx & 63, r = rem >> 3, c = rem & 7;
            d_lam_slots_0[b * 512 + idx] = 0.5f * (F.d_lam_slots[d][r][c] + F.d_lam_slots[d][c][r]);
        }
        if (tid < 32) d_v_prev_0[b * 32 + tid] = F.d_v_prev[tid];
        for (int idx = tid; idx < 256; idx += 128) d_jac_prev_0[b * 256 + idx] = F.d_jac_prev[idx >> 3][idx & 7];
        if (tid < 8) d_d_prev_st_0[b * 8 + tid] = F.d_d_prev_st[tid];
        if (tid < 64) {
            int r = tid >> 3, c = tid & 7;
            float dl0 = 0.5f * (d_lam_last_out[b * 64 + r * 8 + c] + d_lam_last_out[b * 64 + c * 8 + r]);
            d_lam_last_0[b * 64 + tid] = (last_valid_t_global < 0) ? dl0 : 0.0f;
        }
    }

    if (tid < 64) d_torus_per_b[b * 64 + tid] = F.d_torus_loc[tid >> 4][tid & 15];
    if (tid < 8) d_theta_q_per_b[b * 8 + tid] = F.d_theta_q_loc[tid];
    for (int idx = tid; idx < 16 * 32; idx += 128) d_wq_per_b[b * 512 + idx] = F.d_wq_loc[idx >> 5][idx & 31];
    for (int idx = tid; idx < 16 * 8; idx += 128) d_wk_per_b[b * 128 + idx] = F.d_wk_loc[idx >> 3][idx & 7];
    for (int idx = tid; idx < 32 * 8; idx += 128) d_wv_per_b[b * 256 + idx] = F.d_wv_loc[idx >> 3][idx & 7];
    if (tid == 0) d_gamma_per_b[b] = F.d_gamma_attn_loc;
}

// ------------------------------------------------------------------------------
// Op 2: Segment-Checkpointed HybridKVRingAutograd Forward + Backward Kernels
// ------------------------------------------------------------------------------

struct alignas(16) KVCkpt {
    float k_tape[MAX_M_KV][D_KV]; // 2048 B
    float v_tape[MAX_M_KV][D_KV]; // 2048 B
    float filled[MAX_M_KV];       // 64 B
    float ptr[MAX_M_KV];          // 64 B -> 4224 B
};

extern "C" __global__ void kv_ring_fwd_kernel(
    int B, int T, int M, int ckpt_stride, int num_chunks, int save_ckpt_flag,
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
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    float inv_sqrt = 1.0f / sqrtf((float)D_KV);

    __shared__ KVCkpt S;
    __shared__ float qv[D_KV], kv[D_KV], vv[D_KV], attn[MAX_M_KV];

    for (int idx = tid; idx < M * D_KV; idx += 32) {
        int m = idx >> 5, d = idx & 31;
        S.k_tape[m][d] = k_tape_0[b * M * D_KV + idx];
        S.v_tape[m][d] = v_tape_0[b * M * D_KV + idx];
    }
    if (tid < M) {
        S.filled[tid] = filled_0[b * M + tid];
        S.ptr[tid] = ptr_0[b * M + tid];
    }
    __syncwarp(0xffffffffu);

    for (int t = 0; t < T; ++t) {
        if (save_ckpt_flag && (t % ckpt_stride) == 0) {
            int c = t / ckpt_stride;
            KVCkpt* dst = &ckpt_buf[b * num_chunks + c];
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

        int bt = b * T + t;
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

        if (valid_blk[bt] != 0) {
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
        k_tape_T[b * M * D_KV + idx] = S.k_tape[m][d];
        v_tape_T[b * M * D_KV + idx] = S.v_tape[m][d];
    }
    if (tid < M) {
        filled_T[b * M + tid] = S.filled[tid];
        ptr_T[b * M + tid] = S.ptr[tid];
    }
}

extern "C" __global__ void kv_ring_bwd_kernel(
    int B, int T, int M, int ckpt_stride, int num_chunks,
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
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    float inv_sqrt = 1.0f / sqrtf((float)D_KV);

    extern __shared__ unsigned char smem_raw[];
    int n_sub = (ckpt_stride + 3) / 4;
    KVCkpt* sub_ckpt = reinterpret_cast<KVCkpt*>(smem_raw);
    KVCkpt* local_snaps = reinterpret_cast<KVCkpt*>(smem_raw + (size_t)n_sub * sizeof(KVCkpt)); // 4 slots
    KVCkpt* rep = reinterpret_cast<KVCkpt*>(smem_raw + (size_t)(n_sub + 4) * sizeof(KVCkpt));
    KVCkpt* dS = reinterpret_cast<KVCkpt*>(smem_raw + (size_t)(n_sub + 5) * sizeof(KVCkpt));
    float* vec_buf = reinterpret_cast<float*>(smem_raw + (size_t)(n_sub + 6) * sizeof(KVCkpt));
    // vec_buf: qv[32], kv[32], vv[32], dout[32], attn[16], d_w[16], d_s[16], d_u[16], d_ptr_next[16]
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
        dS->k_tape[m][d] = d_k_tape_T[b * M * D_KV + idx];
        dS->v_tape[m][d] = d_v_tape_T[b * M * D_KV + idx];
    }
    if (tid < M) {
        dS->filled[tid] = d_filled_T[b * M + tid];
        dS->ptr[tid] = d_ptr_T[b * M + tid];
    }
    __syncwarp(0xffffffffu);

    for (int ch = num_chunks - 1; ch >= 0; --ch) {
        int t_start = ch * ckpt_stride;
        int n_steps = T - t_start;
        if (n_steps > ckpt_stride) n_steps = ckpt_stride;

        // Forward replay across chunk to populate sub_ckpt[0..n_sub-1]
        const KVCkpt* src = &ckpt_buf[b * num_chunks + ch];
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
            int bt = b * T + (t_start + s);
            if (valid_blk[bt] != 0) {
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

        // Reverse over 4-step sub-blocks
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
                int bt = b * T + (t_start + ss);
                if (valid_blk[bt] == 0) {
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
                int bt = b * T + t;
                KVCkpt& pre = local_snaps[ls];

                qv[lane] = q_all[bt * D_KV + lane];
                kv[lane] = k_all[bt * D_KV + lane];
                vv[lane] = v_all[bt * D_KV + lane];
                dout[lane] = d_out_seq[bt * D_KV + lane];
                __syncwarp(0xffffffffu);

                // Recompute attention at pre-step state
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

                // 1. Tape update backward (if valid)
                if (valid_blk[bt] != 0) {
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

                // 2. Attention read backward (always active)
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
        d_k_tape_0[b * M * D_KV + idx] = dS->k_tape[m][d];
        d_v_tape_0[b * M * D_KV + idx] = dS->v_tape[m][d];
    }
    if (tid < M) {
        d_filled_0[b * M + tid] = dS->filled[tid];
        d_ptr_0[b * M + tid] = dS->ptr[tid];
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
    _chk(lib.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"persistent_cabinet_autograd.cu", 0, None, None))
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


def _get_cpp_ext():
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
        name="imm_persistent_cabinet_autograd_v120_ext",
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
    hsh = hashlib.sha256(_CUDA_AUTOGRAD_SRC.encode("utf-8")).hexdigest()[:16]
    key = (arch, hsh)
    if key in _MOD_CACHE:
        return _get_cpp_ext(), _MOD_CACHE[key]

    _ = torch.empty(1, device=dev)
    ext = _get_cpp_ext()
    cubin = _compile_cubin_nvrtc(_CUDA_AUTOGRAD_SRC, arch)
    mod_ptr = ext.load_cubin_module(cubin)
    names = [
        "test_chol8_solve_bwd_kernel",
        "test_riccati_bwd_kernel",
        "test_xattn_jac_bwd_kernel",
        "test_monoid_stage_bwd_kernel",
        "cabinet_fwd_kernel",
        "cabinet_bwd_kernel",
        "kv_ring_fwd_kernel",
        "kv_ring_bwd_kernel",
    ]
    fns = {nm: ext.get_kernel_func(mod_ptr, nm) for nm in names}
    # Allow up to 100 KB dynamic smem on sm_86 / sm_120 (max_smem_optin = 101,376 B)
    ext.set_func_max_smem(fns["cabinet_bwd_kernel"], 100352)
    ext.set_func_max_smem(fns["kv_ring_bwd_kernel"], 100352)
    _MOD_CACHE[key] = fns
    return ext, fns


def _cabinet_bwd_smem_bytes(ckpt_stride: int, n_iters: int) -> int:
    # Align sizes identically to CUDA struct BwdFixed/SubSnap/StepTape
    fixed_bytes = 26624  # generous upper bound >= sizeof(BwdFixed)
    n_sub = (ckpt_stride + 3) // 4
    sub_bytes = n_sub * 1664
    local_bytes = 4 * 1664
    tape_bytes = ckpt_stride * 1664
    gn_bytes = (ckpt_stride * 4 * 8 * 4) if n_iters > 1 else 0
    return fixed_bytes + sub_bytes + local_bytes + tape_bytes + gn_bytes


def _kv_bwd_smem_bytes(ckpt_stride: int) -> int:
    n_sub = (ckpt_stride + 3) // 4
    ckpt_bytes = 4224
    vec_bytes = 256 * 4
    return (n_sub + 6) * ckpt_bytes + vec_bytes


# ==============================================================================
# Op 1: PersistentCabinetAutograd
# ==============================================================================


class PersistentCabinetAutograd(torch.autograd.Function):
    """Segment-checkpointed IEEE FP32 Forward + Backward persistent CUDA cabinet op."""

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
        use_bilinear_coupling: bool,
        control_mode: bool,
        n_iters: int,
        gamma_prior: float,
        damping: float,
        ckpt_stride: int,
    ) -> tuple[torch.Tensor, ...]:
        enforce_strict_fp32()
        assert ckpt_stride in (8, 16, 32), f"ckpt_stride must be 8, 16, or 32; got {ckpt_stride}"
        assert n_iters in (1, 3), f"n_iters must be 1 or 3; got {n_iters}"
        dev = v_seq.device
        b, t_len, _ = v_seq.shape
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
        tq_c = theta_q.contiguous()
        gam_f = float(gamma_attn.item())

        has_beta = beta is not None
        beta_c = beta.reshape(b, t_len).contiguous() if beta is not None else torch.empty(0, device=dev, dtype=torch.float32)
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

        # Outputs
        v_hat_seq = torch.empty(b, t_len, D_STATE, device=dev, dtype=torch.float32)
        v_last = torch.empty(b, D_STATE, device=dev, dtype=torch.float32)
        jac_last = torch.empty(b, D_STATE, K_STAGES, device=dev, dtype=torch.float32)
        lam_last = torch.empty(b, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
        mu_slots_T = torch.empty(b, K_CAB, K_STAGES, device=dev, dtype=torch.float32)
        lam_slots_T = torch.empty(b, K_CAB, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
        g_bar_T = torch.empty(b, K_CAB, K_STAGES, device=dev, dtype=torch.float32)
        v_prev_T = torch.empty(b, D_STATE, device=dev, dtype=torch.float32)
        jac_prev_T = torch.empty(b, D_STATE, K_STAGES, device=dev, dtype=torch.float32)
        d_prev_st_T = torch.empty(b, K_CAB, device=dev, dtype=torch.float32)
        started_T_u8 = torch.empty(b, device=dev, dtype=torch.uint8)
        last_valid_t = torch.empty(b, device=dev, dtype=torch.int32)
        # StateCkpt is 3008 B = 752 floats; allocate 4 B placeholder under no_grad
        save_ckpt = 1 if any(ctx.needs_input_grad) else 0
        if save_ckpt:
            ckpt_buf = torch.empty((b, num_chunks, 752), device=dev, dtype=torch.float32)
        else:
            ckpt_buf = torch.empty(1, device=dev, dtype=torch.float32)

        ext, fns = _get_kernels(dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        i_args = [
            b, t_len, ckpt_stride, num_chunks, n_iters,
            int(use_u1_sinks), int(use_mid_xattn), int(use_vec_riccati),
            int(use_bilinear_coupling), int(control_mode), int(has_beta), int(has_init), int(save_ckpt),
        ]
        f_args = [float(gamma_prior), float(damping), gam_f]
        p_args = [
            v_seq_c.data_ptr(), v0_seq_c.data_ptr(), alpha_c.data_ptr(), el_c.data_ptr(), pa_c.data_ptr(),
            ccb_c.data_ptr(), pcb_c.data_ptr(), phi_c.data_ptr(), psi_c.data_ptr(), beta_c.data_ptr(),
            route_c.data_ptr(), val_u8.data_ptr(), torus_c.data_ptr(), z_roots.data_ptr(), w_roots.data_ptr(),
            wq_c.data_ptr(), wk_c.data_ptr(), wv_c.data_ptr(), tq_c.data_ptr(),
            mu0_c.data_ptr(), lam0_c.data_ptr(), gb0_c.data_ptr(), vp0_c.data_ptr(),
            jp0_c.data_ptr(), dp0_c.data_ptr(), ll0_c.data_ptr(), st0_u8.data_ptr(),
            v_hat_seq.data_ptr(), v_last.data_ptr(), jac_last.data_ptr(), lam_last.data_ptr(),
            mu_slots_T.data_ptr(), lam_slots_T.data_ptr(), g_bar_T.data_ptr(),
            v_prev_T.data_ptr(), jac_prev_T.data_ptr(), d_prev_st_T.data_ptr(),
            started_T_u8.data_ptr(), last_valid_t.data_ptr(), ckpt_buf.data_ptr(),
        ]
        ext.launch_kernel_raw(fns["cabinet_fwd_kernel"], stream_ptr, b, 128, 0, i_args, f_args, p_args)

        started_T = started_T_u8.to(dtype=torch.bool)
        ctx.mark_non_differentiable(started_T)
        ctx.save_for_backward(
            v_seq_c, v0_seq_c, alpha_c, el_c, pa_c, ccb_c, pcb_c, phi_c, psi_c, beta_c,
            route_c, val_u8, torus_c, z_roots, w_roots, wq_c, wk_c, wv_c, tq_c,
            ckpt_buf, last_valid_t,
        )
        ctx.cfg = {
            "b": b,
            "t_len": t_len,
            "ckpt_stride": ckpt_stride,
            "num_chunks": num_chunks,
            "n_iters": n_iters,
            "use_u1_sinks": use_u1_sinks,
            "use_mid_xattn": use_mid_xattn,
            "use_vec_riccati": use_vec_riccati,
            "use_bilinear_coupling": use_bilinear_coupling,
            "control_mode": control_mode,
            "has_beta": has_beta,
            "beta_ndim": beta.dim() if beta is not None else 0,
            "beta_shape": tuple(beta.shape) if beta is not None else (),
            "has_init": has_init,
            "gamma_prior": float(gamma_prior),
            "damping": float(damping),
            "gam_f": gam_f,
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
            route_c, val_u8, torus_c, z_roots, w_roots, wq_c, wk_c, wv_c, tq_c,
            ckpt_buf, last_valid_t,
        ) = ctx.saved_tensors
        cfg = ctx.cfg
        b = cfg["b"]
        t_len = cfg["t_len"]
        ckpt_stride = cfg["ckpt_stride"]
        num_chunks = cfg["num_chunks"]
        n_iters = cfg["n_iters"]
        use_u1_sinks = cfg["use_u1_sinks"]
        use_mid_xattn = cfg["use_mid_xattn"]
        use_vec_riccati = cfg["use_vec_riccati"]
        use_bilinear_coupling = cfg["use_bilinear_coupling"]
        control_mode = cfg["control_mode"]
        has_beta = cfg["has_beta"]
        has_init = cfg["has_init"]
        dev = v_seq_c.device

        def _g(idx: int, shape: tuple[int, ...]) -> torch.Tensor:
            g = grad_outputs[idx]
            return g.contiguous() if g is not None else torch.zeros(shape, device=dev, dtype=torch.float32)

        d_v_hat_seq = _g(0, (b, t_len, D_STATE))
        d_v_last = _g(1, (b, D_STATE))
        d_jac_last = _g(2, (b, D_STATE, K_STAGES))
        d_lam_last = _g(3, (b, K_STAGES, K_STAGES))
        d_mu_slots_T = _g(4, (b, K_CAB, K_STAGES))
        d_lam_slots_T = _g(5, (b, K_CAB, K_STAGES, K_STAGES))
        d_g_bar_T = _g(6, (b, K_CAB, K_STAGES))
        d_v_prev_T = _g(7, (b, D_STATE))
        d_jac_prev_T = _g(8, (b, D_STATE, K_STAGES))
        d_d_prev_st_T = _g(9, (b, K_CAB))

        d_v_seq = torch.empty(b, t_len, D_STATE, device=dev, dtype=torch.float32)
        d_v0_seq = torch.empty(b, t_len, D_STATE, device=dev, dtype=torch.float32)
        d_alpha = torch.empty(b, t_len, K_STAGES, device=dev, dtype=torch.float32)
        d_el = torch.empty(b, t_len, K_STAGES, device=dev, dtype=torch.float32)
        d_pa = torch.empty(b, t_len, K_STAGES, D_STATE, device=dev, dtype=torch.float32)
        d_route = torch.empty(b, t_len, K_CAB, device=dev, dtype=torch.float32)

        empty = torch.empty(0, device=dev, dtype=torch.float32)
        d_ccb = torch.empty(b, t_len, K_STAGES, device=dev, dtype=torch.float32) if use_u1_sinks else empty
        d_pcb = torch.empty(b, t_len, K_STAGES, D_STATE, device=dev, dtype=torch.float32) if use_u1_sinks else empty
        d_phi = torch.empty(b, t_len, K_STAGES, K_STAGES, device=dev, dtype=torch.float32) if use_bilinear_coupling else empty
        d_psi = torch.empty(b, t_len, K_STAGES, K_STAGES, device=dev, dtype=torch.float32) if use_bilinear_coupling else empty
        d_beta = torch.empty(b, t_len, device=dev, dtype=torch.float32) if has_beta else empty

        d_torus_b = torch.empty(b, 4, 16, device=dev, dtype=torch.float32)
        d_B_schur_b = torch.empty(b, 4, D_STATE, D_STATE, device=dev, dtype=torch.float32)
        d_wq_b = torch.empty(b, XATTN_D, D_STATE, device=dev, dtype=torch.float32)
        d_wk_b = torch.empty(b, XATTN_D, K_STAGES, device=dev, dtype=torch.float32)
        d_wv_b = torch.empty(b, D_STATE, K_STAGES, device=dev, dtype=torch.float32)
        d_gamma_b = torch.empty(b, device=dev, dtype=torch.float32)
        d_tq_b = torch.empty(b, K_STAGES, device=dev, dtype=torch.float32)

        if has_init:
            d_mu0 = torch.empty(b, K_CAB, K_STAGES, device=dev, dtype=torch.float32)
            d_lam0 = torch.empty(b, K_CAB, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
            d_gb0 = torch.empty(b, K_CAB, K_STAGES, device=dev, dtype=torch.float32)
            d_vp0 = torch.empty(b, D_STATE, device=dev, dtype=torch.float32)
            d_jp0 = torch.empty(b, D_STATE, K_STAGES, device=dev, dtype=torch.float32)
            d_dp0 = torch.empty(b, K_CAB, device=dev, dtype=torch.float32)
            d_ll0 = torch.empty(b, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
        else:
            d_mu0 = d_lam0 = d_gb0 = d_vp0 = d_jp0 = d_dp0 = d_ll0 = empty

        ext, fns = _get_kernels(dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        smem_bytes = _cabinet_bwd_smem_bytes(ckpt_stride, n_iters)
        i_args = [
            b, t_len, ckpt_stride, num_chunks, n_iters,
            int(use_u1_sinks), int(use_mid_xattn), int(use_vec_riccati),
            int(use_bilinear_coupling), int(control_mode), int(has_beta), int(has_init),
        ]
        f_args = [cfg["gamma_prior"], cfg["damping"], cfg["gam_f"]]
        p_args = [
            v_seq_c.data_ptr(), v0_seq_c.data_ptr(), alpha_c.data_ptr(), el_c.data_ptr(), pa_c.data_ptr(),
            ccb_c.data_ptr(), pcb_c.data_ptr(), phi_c.data_ptr(), psi_c.data_ptr(), beta_c.data_ptr(),
            route_c.data_ptr(), val_u8.data_ptr(), torus_c.data_ptr(), z_roots.data_ptr(), w_roots.data_ptr(),
            wq_c.data_ptr(), wk_c.data_ptr(), wv_c.data_ptr(), tq_c.data_ptr(),
            ckpt_buf.data_ptr(), last_valid_t.data_ptr(),
            d_v_hat_seq.data_ptr(), d_v_last.data_ptr(), d_jac_last.data_ptr(), d_lam_last.data_ptr(),
            d_mu_slots_T.data_ptr(), d_lam_slots_T.data_ptr(), d_g_bar_T.data_ptr(),
            d_v_prev_T.data_ptr(), d_jac_prev_T.data_ptr(), d_d_prev_st_T.data_ptr(),
            d_v_seq.data_ptr(), d_v0_seq.data_ptr(), d_alpha.data_ptr(), d_el.data_ptr(), d_pa.data_ptr(),
            d_ccb.data_ptr(), d_pcb.data_ptr(), d_phi.data_ptr(), d_psi.data_ptr(), d_beta.data_ptr(), d_route.data_ptr(),
            d_torus_b.data_ptr(), d_B_schur_b.data_ptr(), d_wq_b.data_ptr(), d_wk_b.data_ptr(),
            d_wv_b.data_ptr(), d_gamma_b.data_ptr(), d_tq_b.data_ptr(),
            d_mu0.data_ptr(), d_lam0.data_ptr(), d_gb0.data_ptr(), d_vp0.data_ptr(),
            d_jp0.data_ptr(), d_dp0.data_ptr(), d_ll0.data_ptr(),
        ]
        ext.launch_kernel_raw(fns["cabinet_bwd_kernel"], stream_ptr, b, 128, smem_bytes, i_args, f_args, p_args)

        def _det_sum(x: torch.Tensor) -> torch.Tensor:
            return x.sum(dim=0, dtype=torch.float64).to(dtype=torch.float32)

        d_torus = _det_sum(d_torus_b)
        d_B_schur = _det_sum(d_B_schur_b)
        d_g_roots = torch.bmm(torch.bmm(z_roots, d_B_schur), z_roots.transpose(-1, -2))
        d_wq = _det_sum(d_wq_b)
        d_wk = _det_sum(d_wk_b)
        d_wv = _det_sum(d_wv_b)
        d_gamma = _det_sum(d_gamma_b)
        d_tq = _det_sum(d_tq_b)

        needs = cfg["needs_grad"]
        d_beta_out = d_beta.view(cfg["beta_shape"]) if (has_beta and needs[18]) else None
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
            d_ccb if (use_u1_sinks and needs[14]) else None,
            d_pcb if (use_u1_sinks and needs[15]) else None,
            d_phi if (use_bilinear_coupling and needs[16]) else None,
            d_psi if (use_bilinear_coupling and needs[17]) else None,
            d_beta_out,
            d_mu0 if (has_init and needs[19]) else None,
            d_lam0 if (has_init and needs[20]) else None,
            d_gb0 if (has_init and needs[21]) else None,
            d_vp0 if (has_init and needs[22]) else None,
            d_jp0 if (has_init and needs[23]) else None,
            d_dp0 if (has_init and needs[24]) else None,
            d_ll0 if (has_init and needs[25]) else None,
            None,  # started_0
            None, None, None, None, None, None, None, None, None,
        )


def persistent_cabinet_autograd(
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
    c_cb: torch.Tensor | None = None,
    p_cb: torch.Tensor | None = None,
    phi: torch.Tensor | None = None,
    psi: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    init_state: tuple[torch.Tensor, ...] | None = None,
    use_u1_sinks: bool = True,
    use_mid_xattn: bool = True,
    use_vec_riccati: bool = True,
    use_bilinear_coupling: bool = False,
    control_mode: bool = False,
    n_iters: int = 1,
    gamma_prior: float = 0.3,
    damping: float = 0.02,
    ckpt_stride: int = 16,
) -> tuple[torch.Tensor, ...]:
    """Clean Python wrapper for PersistentCabinetAutograd."""
    if init_state is not None:
        mu0, lam0, gb0, vp0, jp0, dp0, ll0, st0 = init_state
    else:
        mu0 = lam0 = gb0 = vp0 = jp0 = dp0 = ll0 = st0 = None
    return PersistentCabinetAutograd.apply(
        v_seq, v0_seq, alpha, erase_logit, p_anc, route_st, valid_blk,
        torus_theta, g_roots, w_xattn_q, w_xattn_k, w_xattn_v, gamma_attn, theta_q,
        c_cb, p_cb, phi, psi, beta,
        mu0, lam0, gb0, vp0, jp0, dp0, ll0, st0,
        bool(use_u1_sinks), bool(use_mid_xattn), bool(use_vec_riccati),
        bool(use_bilinear_coupling), bool(control_mode),
        int(n_iters), float(gamma_prior), float(damping), int(ckpt_stride),
    )


# ==============================================================================
# Op 2: HybridKVRingAutograd
# ==============================================================================


class HybridKVRingAutograd(torch.autograd.Function):
    """Segment-checkpointed IEEE FP32 Forward + Backward HybridKV Ring Tape op."""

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        enforce_strict_fp32()
        assert ckpt_stride in (8, 16, 32), f"ckpt_stride must be 8, 16, or 32; got {ckpt_stride}"
        b, t_len, d_kv = q_all.shape
        m_kv = k_tape_0.shape[1]
        assert d_kv == D_KV and m_kv <= MAX_M_KV
        dev = q_all.device
        num_chunks = max(1, (t_len + ckpt_stride - 1) // ckpt_stride)

        q_c = q_all.contiguous()
        k_c = k_all.contiguous()
        v_c = v_all.contiguous()
        g_c = g_all.reshape(b, t_len).contiguous()
        val_u8 = valid_blk.to(dtype=torch.uint8).contiguous()
        kt0_c = k_tape_0.contiguous()
        vt0_c = v_tape_0.contiguous()
        f0_c = filled_0.contiguous()
        p0_c = ptr_0.contiguous()

        out_seq = torch.empty(b, t_len, D_KV, device=dev, dtype=torch.float32)
        kt_T = torch.empty(b, m_kv, D_KV, device=dev, dtype=torch.float32)
        vt_T = torch.empty(b, m_kv, D_KV, device=dev, dtype=torch.float32)
        f_T = torch.empty(b, m_kv, device=dev, dtype=torch.float32)
        p_T = torch.empty(b, m_kv, device=dev, dtype=torch.float32)
        # KVCkpt is 4224 B = 1056 floats; allocate 4 B placeholder under no_grad
        save_ckpt = 1 if any(ctx.needs_input_grad) else 0
        if save_ckpt:
            ckpt_buf = torch.empty((b, num_chunks, 1056), device=dev, dtype=torch.float32)
        else:
            ckpt_buf = torch.empty(1, device=dev, dtype=torch.float32)

        ext, fns = _get_kernels(dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        i_args = [b, t_len, m_kv, ckpt_stride, num_chunks, int(save_ckpt)]
        p_args = [
            q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(), g_c.data_ptr(), val_u8.data_ptr(),
            kt0_c.data_ptr(), vt0_c.data_ptr(), f0_c.data_ptr(), p0_c.data_ptr(),
            out_seq.data_ptr(), kt_T.data_ptr(), vt_T.data_ptr(), f_T.data_ptr(), p_T.data_ptr(),
            ckpt_buf.data_ptr(),
        ]
        ext.launch_kernel_raw(fns["kv_ring_fwd_kernel"], stream_ptr, b, 32, 0, i_args, [], p_args)

        ctx.save_for_backward(q_c, k_c, v_c, g_c, val_u8, ckpt_buf)
        ctx.cfg = {
            "b": b,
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
        t_len = cfg["t_len"]
        m_kv = cfg["m_kv"]
        ckpt_stride = cfg["ckpt_stride"]
        num_chunks = cfg["num_chunks"]
        dev = q_c.device

        def _g(idx: int, shape: tuple[int, ...]) -> torch.Tensor:
            g = grad_outputs[idx]
            return g.contiguous() if g is not None else torch.zeros(shape, device=dev, dtype=torch.float32)

        d_out = _g(0, (b, t_len, D_KV))
        d_kt_T = _g(1, (b, m_kv, D_KV))
        d_vt_T = _g(2, (b, m_kv, D_KV))
        d_f_T = _g(3, (b, m_kv))
        d_p_T = _g(4, (b, m_kv))

        d_q = torch.empty(b, t_len, D_KV, device=dev, dtype=torch.float32)
        d_k = torch.empty(b, t_len, D_KV, device=dev, dtype=torch.float32)
        d_v = torch.empty(b, t_len, D_KV, device=dev, dtype=torch.float32)
        d_g = torch.empty(b, t_len, device=dev, dtype=torch.float32)
        d_kt0 = torch.empty(b, m_kv, D_KV, device=dev, dtype=torch.float32)
        d_vt0 = torch.empty(b, m_kv, D_KV, device=dev, dtype=torch.float32)
        d_f0 = torch.empty(b, m_kv, device=dev, dtype=torch.float32)
        d_p0 = torch.empty(b, m_kv, device=dev, dtype=torch.float32)

        ext, fns = _get_kernels(dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        smem_bytes = _kv_bwd_smem_bytes(ckpt_stride)
        i_args = [b, t_len, m_kv, ckpt_stride, num_chunks]
        p_args = [
            q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(), g_c.data_ptr(), val_u8.data_ptr(),
            ckpt_buf.data_ptr(),
            d_out.data_ptr(), d_kt_T.data_ptr(), d_vt_T.data_ptr(), d_f_T.data_ptr(), d_p_T.data_ptr(),
            d_q.data_ptr(), d_k.data_ptr(), d_v.data_ptr(), d_g.data_ptr(),
            d_kt0.data_ptr(), d_vt0.data_ptr(), d_f0.data_ptr(), d_p0.data_ptr(),
        ]
        ext.launch_kernel_raw(fns["kv_ring_bwd_kernel"], stream_ptr, b, 32, smem_bytes, i_args, [], p_args)

        needs = cfg["needs"]
        return (
            d_q if needs[0] else None,
            d_k if needs[1] else None,
            d_v if needs[2] else None,
            d_g.view(cfg["g_shape"]) if needs[3] else None,
            None,  # valid_blk
            d_kt0 if needs[5] else None,
            d_vt0 if needs[6] else None,
            d_f0 if needs[7] else None,
            d_p0 if needs[8] else None,
            None,  # ckpt_stride
        )


def hybrid_kv_ring_autograd(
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
    """Clean Python wrapper for HybridKVRingAutograd."""
    return HybridKVRingAutograd.apply(
        q_all, k_all, v_all, g_all, valid_blk, k_tape_0, v_tape_0, filled_0, ptr_0, int(ckpt_stride)
    )


# ==============================================================================
# Verification Suite (Unit Blocks + Full-Stream E2E + Stride + Speed Smoke)
# ==============================================================================


def _grad_metrics(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float, float]:
    """Return (max_abs_diff, rel_norm_err, cosine_sim)."""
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
    return max_abs, rel_norm, cos


def _elem_rel_err(ref: torch.Tensor, got: torch.Tensor) -> float:
    r = ref.detach().double()
    g = got.detach().double()
    denom = torch.where(r.abs() > 1e-5, r.abs(), r.new_full((), 1e-5))
    return float(((r - g).abs() / denom).max().item())


def _run_unit_tests(dev: torch.device) -> None:
    print("=== 1. Per-Block Backward Unit Tests (torch.autograd.grad vs CUDA) ===")
    ext, fns = _get_kernels(dev)
    stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
    g_cpu = torch.Generator(device="cpu").manual_seed(20901)

    # 1a. chol8_solve_bwd
    n = 16
    m = 0.4 * torch.randn(n, 8, 8, generator=g_cpu, dtype=torch.float32)
    a_spd = (m @ m.transpose(-1, -2) + 0.5 * torch.eye(8)).to(dev).requires_grad_(True)
    b_vec = torch.randn(n, 8, generator=g_cpu, dtype=torch.float32, device="cpu").to(dev).requires_grad_(True)
    dx = torch.randn(n, 8, generator=g_cpu, dtype=torch.float32, device="cpu").to(dev)
    x_ref = torch.linalg.solve(0.5 * (a_spd + a_spd.transpose(-1, -2)), b_vec.unsqueeze(-1)).squeeze(-1)
    ga_ref, gb_ref = torch.autograd.grad((x_ref * dx).sum(), (a_spd, b_vec))
    x_out = torch.empty_like(x_ref)
    ga_cuda = torch.empty_like(a_spd)
    gb_cuda = torch.empty_like(b_vec)
    ext.launch_kernel_raw(
        fns["test_chol8_solve_bwd_kernel"], stream_ptr, n, 32, 0,
        [n], [], [a_spd.data_ptr(), b_vec.data_ptr(), dx.data_ptr(), x_out.data_ptr(), ga_cuda.data_ptr(), gb_cuda.data_ptr()],
    )
    print(f"  [chol8_solve_bwd] fwd_diff={(x_ref - x_out).abs().max().item():.2e} | "
          f"A_rel={_grad_metrics(ga_ref, ga_cuda)[1]:.2e} cos={_grad_metrics(ga_ref, ga_cuda)[2]:.7f} | "
          f"b_rel={_grad_metrics(gb_ref, gb_cuda)[1]:.2e} cos={_grad_metrics(gb_ref, gb_cuda)[2]:.7f}")
    assert _grad_metrics(ga_ref, ga_cuda)[1] < 1e-4 and _grad_metrics(gb_ref, gb_cuda)[1] < 1e-4

    # 1b. riccati_bwd
    m2 = 0.4 * torch.randn(n, 8, 8, generator=g_cpu)
    lam_in = (m2 @ m2.transpose(-1, -2) + 0.4 * torch.eye(8)).to(dev).requires_grad_(True)
    theta_q = (-1.5 + 0.5 * torch.randn(8, generator=g_cpu)).to(dev).requires_grad_(True)
    beta_v = torch.sigmoid(torch.randn(n, generator=g_cpu)).to(dev).requires_grad_(True)
    dlout = torch.randn(n, 8, 8, generator=g_cpu).to(dev)
    lout_ref = _ref_riccati_diffuse(lam_in, theta_q, beta_v)
    gl_ref, gtq_ref, gb_ref = torch.autograd.grad((lout_ref * dlout).sum(), (lam_in, theta_q, beta_v))
    lout_c = torch.empty_like(lout_ref)
    gl_c = torch.empty_like(lam_in)
    gtq_b = torch.empty(n, 8, device=dev, dtype=torch.float32)
    gb_c = torch.empty_like(beta_v)
    ext.launch_kernel_raw(
        fns["test_riccati_bwd_kernel"], stream_ptr, n, 32, 0,
        [n], [], [lam_in.data_ptr(), theta_q.data_ptr(), beta_v.data_ptr(), dlout.data_ptr(),
                  lout_c.data_ptr(), gl_c.data_ptr(), gtq_b.data_ptr(), gb_c.data_ptr()],
    )
    gtq_c = gtq_b.sum(dim=0, dtype=torch.float64).to(torch.float32)
    print(f"  [riccati_bwd] fwd_diff={(lout_ref - lout_c).abs().max().item():.2e} | "
          f"lam_rel={_grad_metrics(gl_ref, gl_c)[1]:.2e} | tq_rel={_grad_metrics(gtq_ref, gtq_c)[1]:.2e} | "
          f"beta_rel={_grad_metrics(gb_ref, gb_c)[1]:.2e}")
    assert max(_grad_metrics(gl_ref, gl_c)[1], _grad_metrics(gtq_ref, gtq_c)[1], _grad_metrics(gb_ref, gb_c)[1]) < 1e-4

    # 1c. frechet_schur_bwd (via monoid with use_u1_sinks=False, use_mid_xattn=False, use_bilinear=False)
    v0 = torch.randn(n, 32, generator=g_cpu).to(dev).requires_grad_(True)
    al = torch.sigmoid(torch.randn(n, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    el = torch.randn(n, 8, generator=g_cpu).to(dev).requires_grad_(True)
    pa = torch.randn(n, 8, 32, generator=g_cpu).to(dev).requires_grad_(True)
    m_v = (0.4 * torch.randn(n, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    torus = (0.5 * torch.randn(4, 16, generator=g_cpu)).to(dev).requires_grad_(True)
    rs = (0.25 * torch.randn(4, 32, 32, generator=g_cpu)).to(dev)
    g_roots = (rs - rs.transpose(-1, -2)).detach().requires_grad_(True)
    wq = torch.randn(16, 32, generator=g_cpu).to(dev) * 0.2
    wk = torch.randn(16, 8, generator=g_cpu).to(dev) * 0.2
    wv = torch.randn(32, 8, generator=g_cpu).to(dev) * 0.2
    gam = torch.tensor(0.15, device=dev)
    wq.requires_grad_(True); wk.requires_grad_(True); wv.requires_grad_(True); gam.requires_grad_(True)
    mu_s = (0.3 * torch.randn(n, 8, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    ccb = torch.randn(n, 8, generator=g_cpu).to(dev).requires_grad_(True)
    pcb = (0.2 * torch.randn(n, 8, 32, generator=g_cpu)).to(dev).requires_grad_(True)
    phi = (torch.eye(8).unsqueeze(0) + 0.1 * torch.randn(n, 8, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    psi = (0.1 * torch.randn(n, 8, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    beta_m = torch.sigmoid(torch.randn(n, generator=g_cpu)).to(dev).requires_grad_(True)

    # 1d. xattn_jac_bwd isolated test
    vm = torch.randn(n, 32, generator=g_cpu).to(dev).requires_grad_(True)
    jm = torch.randn(n, 32, 8, generator=g_cpu).to(dev).requires_grad_(True)
    q_x = F.linear(vm, wq)
    kp_x = F.linear(mu_s, wk)
    vp_x = F.linear(mu_s, wv)
    aw_x = torch.softmax(torch.einsum("nd,njd->nj", q_x, kp_x) / 4.0, dim=-1)
    vo_ref = vm + gam * torch.einsum("nj,njd->nd", aw_x, vp_x)
    kb_x = (aw_x.unsqueeze(-1) * kp_x).sum(dim=1, keepdim=True)
    dq_x = F.linear(jm.transpose(-1, -2), wq)
    jo_ref = jm + gam * torch.einsum("nkj,njd->ndk", (torch.einsum("nkd,njd->nkj", dq_x, kp_x - kb_x) / 4.0) * aw_x.unsqueeze(1), vp_x)
    dvo = torch.randn_like(vo_ref)
    djo = torch.randn_like(jo_ref)
    xa_refs = torch.autograd.grad((vo_ref * dvo).sum() + (jo_ref * djo).sum(), (vm, jm, mu_s, wq, wk, wv, gam))
    vo_c = torch.empty_like(vo_ref); jo_c = torch.empty_like(jo_ref)
    dvm_c = torch.empty_like(vm); djm_c = torch.empty_like(jm); dmu_c = torch.empty_like(mu_s)
    dwq_b = torch.empty(n, 16, 32, device=dev); dwk_b = torch.empty(n, 16, 8, device=dev)
    dwv_b = torch.empty(n, 32, 8, device=dev); dgam_b = torch.empty(n, device=dev)
    ext.launch_kernel_raw(
        fns["test_xattn_jac_bwd_kernel"], stream_ptr, n, 32, 0,
        [n], [float(gam.item())],
        [vm.data_ptr(), jm.data_ptr(), mu_s.data_ptr(), wq.data_ptr(), wk.data_ptr(), wv.data_ptr(),
         dvo.data_ptr(), djo.data_ptr(), vo_c.data_ptr(), jo_c.data_ptr(),
         dvm_c.data_ptr(), djm_c.data_ptr(), dmu_c.data_ptr(),
         dwq_b.data_ptr(), dwk_b.data_ptr(), dwv_b.data_ptr(), dgam_b.data_ptr()],
    )
    xa_gots = (
        dvm_c, djm_c, dmu_c,
        dwq_b.sum(dim=0, dtype=torch.float64).to(torch.float32),
        dwk_b.sum(dim=0, dtype=torch.float64).to(torch.float32),
        dwv_b.sum(dim=0, dtype=torch.float64).to(torch.float32),
        dgam_b.sum(dim=0, dtype=torch.float64).to(torch.float32),
    )
    max_xa_rel = max(_grad_metrics(r, g)[1] for r, g in zip(xa_refs, xa_gots))
    min_xa_cos = min(_grad_metrics(r, g)[2] for r, g in zip(xa_refs, xa_gots))
    print(f"  [xattn_jac_bwd] fwd_diff={max((vo_ref-vo_c).abs().max().item(), (jo_ref-jo_c).abs().max().item()):.2e} | "
          f"max_rel={max_xa_rel:.2e} min_cos={min_xa_cos:.7f}")
    assert max_xa_rel < 1e-4 and min_xa_cos >= 0.99999

    # 1e. frechet_schur_bwd + monoid_stage_bwd (both non-bilinear and bilinear+U1+xattn!)
    z_roots, w_roots = build_schur_buffers(g_roots)
    for tag, u1, mx, bi in [("I1_std", True, True, False), ("I3_bilinear", True, True, True)]:
        vo_m, jo_m = _ref_monoid_step(
            v0, al, el, pa, m_v, torus, g_roots, wq, wk, wv, gam,
            c_cb=ccb, p_cb=pcb, phi=phi, psi=psi, beta=beta_m, mu_slots=mu_s,
            use_u1_sinks=u1, use_mid_xattn=mx, use_bilinear_coupling=bi,
        )
        dvo_m = torch.randn_like(vo_m); djo_m = torch.randn_like(jo_m)
        targets = [v0, el, pa, beta_m, m_v, torus, g_roots]
        if bi:
            targets += [phi, psi]
        else:
            targets += [al]
        if u1:
            targets += [ccb, pcb]
        if mx:
            targets += [mu_s, wq, wk, wv, gam]
        refs_m = torch.autograd.grad((vo_m * dvo_m).sum() + (jo_m * djo_m).sum(), targets)

        vo_mc = torch.empty_like(vo_m); jo_mc = torch.empty_like(jo_m)
        dv0_c = torch.empty_like(v0); dal_c = torch.empty_like(al); del_c = torch.empty_like(el)
        dpa_c = torch.empty_like(pa); dccb_c = torch.empty_like(ccb); dpcb_c = torch.empty_like(pcb)
        dphi_c = torch.empty_like(phi); dpsi_c = torch.empty_like(psi); dbeta_c = torch.empty_like(beta_m)
        dm_c = torch.empty_like(m_v); dmu_c = torch.empty_like(mu_s)
        dtor_b = torch.empty(n, 4, 16, device=dev); dBs_b = torch.empty(n, 4, 32, 32, device=dev)
        dwq_b = torch.empty(n, 16, 32, device=dev); dwk_b = torch.empty(n, 16, 8, device=dev)
        dwv_b = torch.empty(n, 32, 8, device=dev); dgam_b = torch.empty(n, device=dev)
        ext.launch_kernel_raw(
            fns["test_monoid_stage_bwd_kernel"], stream_ptr, n, 32, 0,
            [n, int(u1), int(mx), int(bi)], [float(gam.item())],
            [v0.data_ptr(), al.data_ptr(), el.data_ptr(), pa.data_ptr(),
             ccb.data_ptr(), pcb.data_ptr(), phi.data_ptr(), psi.data_ptr(), beta_m.data_ptr(),
             m_v.data_ptr(), mu_s.data_ptr(), torus.data_ptr(), z_roots.data_ptr(), w_roots.data_ptr(),
             wq.data_ptr(), wk.data_ptr(), wv.data_ptr(), dvo_m.data_ptr(), djo_m.data_ptr(),
             vo_mc.data_ptr(), jo_mc.data_ptr(),
             dv0_c.data_ptr(), dal_c.data_ptr(), del_c.data_ptr(), dpa_c.data_ptr(),
             dccb_c.data_ptr(), dpcb_c.data_ptr(), dphi_c.data_ptr(), dpsi_c.data_ptr(), dbeta_c.data_ptr(),
             dm_c.data_ptr(), dmu_c.data_ptr(), dtor_b.data_ptr(), dBs_b.data_ptr(),
             dwq_b.data_ptr(), dwk_b.data_ptr(), dwv_b.data_ptr(), dgam_b.data_ptr()],
        )
        dBs_sum = dBs_b.sum(dim=0, dtype=torch.float64).to(torch.float32)
        dg_c = torch.bmm(torch.bmm(z_roots, dBs_sum), z_roots.transpose(-1, -2))
        dtor_c = dtor_b.sum(dim=0, dtype=torch.float64).to(torch.float32)
        gots_m = [dv0_c, del_c, dpa_c, dbeta_c, dm_c, dtor_c, dg_c]
        if bi:
            gots_m += [dphi_c, dpsi_c]
        else:
            gots_m += [dal_c]
        if u1:
            gots_m += [dccb_c, dpcb_c]
        if mx:
            gots_m += [
                dmu_c,
                dwq_b.sum(dim=0, dtype=torch.float64).to(torch.float32),
                dwk_b.sum(dim=0, dtype=torch.float64).to(torch.float32),
                dwv_b.sum(dim=0, dtype=torch.float64).to(torch.float32),
                dgam_b.sum(dim=0, dtype=torch.float64).to(torch.float32),
            ]
        max_rel = max(_grad_metrics(r, g)[1] for r, g in zip(refs_m, gots_m))
        min_cos = min(_grad_metrics(r, g)[2] for r, g in zip(refs_m, gots_m))
        g_rel = _grad_metrics(refs_m[6], gots_m[6])[1]
        print(f"  [monoid+frechet_schur:{tag}] fwd_diff={max((vo_m-vo_mc).abs().max().item(), (jo_m-jo_mc).abs().max().item()):.2e} | "
              f"G_roots_rel={g_rel:.2e} | max_rel={max_rel:.2e} min_cos={min_cos:.7f}")
        assert max_rel < 1e-4 and min_cos >= 0.99999

    # 1f. kv_ring_bwd (both M=8 and M=16, with padded valid_blk)
    for m_kv in (8, 16):
        b_kv, t_kv = 6, 32
        qk = torch.randn(b_kv, t_kv, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        kk = torch.randn(b_kv, t_kv, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        vk = torch.randn(b_kv, t_kv, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        gk = torch.sigmoid(torch.randn(b_kv, t_kv, 1, generator=g_cpu)).to(dev).requires_grad_(True)
        val_kv = torch.rand(b_kv, t_kv, generator=g_cpu).to(dev) > 0.15
        kt0 = torch.randn(b_kv, m_kv, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        vt0 = torch.randn(b_kv, m_kv, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
        f0 = (0.1 + 0.9 * torch.rand(b_kv, m_kv, generator=g_cpu)).to(dev).requires_grad_(True)
        p0 = torch.softmax(torch.randn(b_kv, m_kv, generator=g_cpu), dim=-1).to(dev).requires_grad_(True)

        outs_ref = reference_kv_ring(qk, kk, vk, gk, val_kv, kt0, vt0, f0, p0)
        outs_cuda = hybrid_kv_ring_autograd(qk, kk, vk, gk, val_kv, kt0, vt0, f0, p0, ckpt_stride=16)
        fwd_diff = max((r - g).abs().max().item() for r, g in zip(outs_ref, outs_cuda))
        ws = [torch.randn_like(o) for o in outs_ref]
        loss_ref = sum((o * w).sum() for o, w in zip(outs_ref, ws))
        loss_cuda = sum((o * w).sum() for o, w in zip(outs_cuda, ws))
        kv_inps = (qk, kk, vk, gk, kt0, vt0, f0, p0)
        gr_ref = torch.autograd.grad(loss_ref, kv_inps)
        gr_cuda = torch.autograd.grad(loss_cuda, kv_inps)
        max_rel = max(_grad_metrics(r, g)[1] for r, g in zip(gr_ref, gr_cuda))
        min_cos = min(_grad_metrics(r, g)[2] for r, g in zip(gr_ref, gr_cuda))
        print(f"  [kv_ring_bwd M={m_kv}] fwd_diff={fwd_diff:.2e} | max_rel={max_rel:.2e} min_cos={min_cos:.7f}")
        assert fwd_diff <= 1e-5 and max_rel < 1e-4 and min_cos >= 0.99999


def _run_e2e_tests(dev: torch.device) -> None:
    print("=== 2. Full-Stream End-to-End Parity Tests (T in {16, 64, 256}) ===")
    g_cpu = torch.Generator(device="cpu").manual_seed(20902)
    modes = [
        ("I1", dict(use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_bilinear_coupling=False, control_mode=False, use_beta=False, n_iters=1)),
        ("I3", dict(use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_bilinear_coupling=True, control_mode=False, use_beta=False, n_iters=1)),
        ("IMM-Control", dict(use_u1_sinks=False, use_mid_xattn=False, use_vec_riccati=False, use_bilinear_coupling=False, control_mode=True, use_beta=False, n_iters=1)),
        ("IMM-BilinearZeroScaffold", dict(use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_bilinear_coupling=True, control_mode=False, use_beta=True, n_iters=1)),
        ("I3_n3", dict(use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_bilinear_coupling=True, control_mode=False, use_beta=False, n_iters=3)),
    ]

    for t_len in (16, 64, 256):
        b = 4
        for mode_name, mc in modes:
            if t_len == 256 and mode_name == "I3_n3":
                continue
            use_beta = mc["use_beta"]
            u1 = mc["use_u1_sinks"]
            mx = mc["use_mid_xattn"]
            vr = mc["use_vec_riccati"]
            bi = mc["use_bilinear_coupling"]
            ctrl = mc["control_mode"]
            nit = mc["n_iters"]

            v_seq = (0.3 * torch.randn(b, t_len, 32, generator=g_cpu)).to(dev).requires_grad_(True)
            v0_seq = (0.3 * torch.randn(b, t_len, 32, generator=g_cpu)).to(dev).requires_grad_(True)
            alpha = torch.sigmoid(torch.randn(b, t_len, 8, generator=g_cpu)).to(dev).requires_grad_(True)
            el = (-1.0 + 0.5 * torch.randn(b, t_len, 8, generator=g_cpu)).to(dev).requires_grad_(True)
            pa = (0.2 * torch.randn(b, t_len, 8, 32, generator=g_cpu)).to(dev).requires_grad_(True)
            r_lg = torch.randn(b, t_len, 8, generator=g_cpu)
            route_st = torch.softmax(r_lg, dim=-1).to(dev).requires_grad_(True)
            # Mix leading/middle/trailing valid_blk padding
            valid_blk = (torch.rand(b, t_len, generator=g_cpu) > 0.12).to(dev)
            valid_blk[:, 0] = False  # leading pad test
            valid_blk[:, -1] = False  # trailing pad test
            valid_blk[:, 2] = True

            torus = (0.4 * torch.randn(4, 16, generator=g_cpu)).to(dev).requires_grad_(True)
            rs = (0.2 * torch.randn(4, 32, 32, generator=g_cpu)).to(dev)
            g_roots = (rs - rs.transpose(-1, -2)).detach().requires_grad_(True)
            wq = (0.15 * torch.randn(16, 32, generator=g_cpu)).to(dev).requires_grad_(True)
            wk = (0.15 * torch.randn(16, 8, generator=g_cpu)).to(dev).requires_grad_(True)
            wv = (0.15 * torch.randn(32, 8, generator=g_cpu)).to(dev).requires_grad_(True)
            gam = torch.tensor(0.12, device=dev, requires_grad=True)
            tq = (-2.0 + 0.3 * torch.randn(8, generator=g_cpu)).to(dev).requires_grad_(True)

            ccb = (-0.5 + 0.2 * torch.randn(b, t_len, 8, generator=g_cpu)).to(dev).requires_grad_(True) if u1 else None
            pcb = (0.2 * torch.randn(b, t_len, 8, 32, generator=g_cpu)).to(dev).requires_grad_(True) if u1 else None
            phi = (torch.diag_embed(alpha.detach().cpu()) + 0.08 * torch.randn(b, t_len, 8, 8, generator=g_cpu)).to(dev).requires_grad_(True) if bi else None
            psi = (0.08 * torch.randn(b, t_len, 8, 8, generator=g_cpu)).to(dev).requires_grad_(True) if bi else None
            beta = torch.sigmoid(torch.randn(b, t_len, 1, generator=g_cpu)).to(dev).requires_grad_(True) if use_beta else None

            # Non-trivial init_state continuation test on T=64
            if t_len == 64:
                mu0 = (0.2 * torch.randn(b, 8, 8, generator=g_cpu)).to(dev).requires_grad_(True)
                lm = 0.2 * torch.randn(b, 8, 8, 8, generator=g_cpu)
                lam0 = (lm @ lm.transpose(-1, -2) + 0.35 * torch.eye(8)).to(dev).requires_grad_(True)
                gb0 = (0.1 * torch.randn(b, 8, 8, generator=g_cpu)).to(dev).requires_grad_(True)
                vp0 = (0.2 * torch.randn(b, 32, generator=g_cpu)).to(dev).requires_grad_(True)
                jp0 = (0.15 * torch.randn(b, 32, 8, generator=g_cpu)).to(dev).requires_grad_(True)
                dp0 = torch.softmax(torch.randn(b, 8, generator=g_cpu), dim=-1).to(dev).requires_grad_(True)
                ll0 = lam0[:, 0].detach().clone().requires_grad_(True)
                st0 = torch.tensor([True, False, True, False], device=dev)
                init_state = (mu0, lam0, gb0, vp0, jp0, dp0, ll0, st0)
            else:
                init_state = None

            out_ref = reference_cabinet_rollout(
                v_seq, v0_seq, alpha, el, pa, route_st, valid_blk,
                torus, g_roots, wq, wk, wv, gam, tq,
                c_cb=ccb, p_cb=pcb, phi=phi, psi=psi, beta=beta,
                init_state=init_state,
                use_u1_sinks=u1, use_mid_xattn=mx, use_vec_riccati=vr,
                use_bilinear_coupling=bi, control_mode=ctrl, n_iters=nit,
            )
            out_cuda = persistent_cabinet_autograd(
                v_seq, v0_seq, alpha, el, pa, route_st, valid_blk,
                torus, g_roots, wq, wk, wv, gam, tq,
                c_cb=ccb, p_cb=pcb, phi=phi, psi=psi, beta=beta,
                init_state=init_state,
                use_u1_sinks=u1, use_mid_xattn=mx, use_vec_riccati=vr,
                use_bilinear_coupling=bi, control_mode=ctrl, n_iters=nit, ckpt_stride=16,
            )
            fwd_diff = max((r.float() - g.float()).abs().max().item() for r, g in zip(out_ref[:10], out_cuda[:10]))
            assert all(torch.isfinite(x).all() for x in out_cuda[:10])

            weights = [torch.randn_like(o) * 0.2 for o in out_ref[:10]]
            loss_ref = sum((o * w).sum() for o, w in zip(out_ref[:10], weights))
            loss_cuda = sum((o * w).sum() for o, w in zip(out_cuda[:10], weights))

            diff_inputs = [v_seq, v0_seq, el, pa, route_st, torus, g_roots]
            names = ["v_seq", "v0_seq", "el", "pa", "route_st", "torus", "g_roots"]
            if not bi:
                diff_inputs.append(alpha); names.append("alpha")
            if u1:
                diff_inputs += [ccb, pcb]; names += ["c_cb", "p_cb"]
            if bi:
                diff_inputs += [phi, psi]; names += ["phi", "psi"]
            if use_beta:
                diff_inputs.append(beta); names.append("beta")
            if mx:
                diff_inputs += [wq, wk, wv, gam]; names += ["wq", "wk", "wv", "gamma_attn"]
            if vr and not ctrl:
                diff_inputs.append(tq); names.append("theta_q")
            if init_state is not None:
                diff_inputs += [mu0, lam0, vp0, jp0, dp0]
                names += ["mu0", "lam0", "vp0", "jp0", "dp0"]
                if ctrl:
                    diff_inputs.append(gb0); names.append("gb0")

            gr_ref = torch.autograd.grad(loss_ref, diff_inputs, allow_unused=True)
            gr_cuda = torch.autograd.grad(loss_cuda, diff_inputs, allow_unused=True)
            worst_rel = 0.0
            worst_elem = 0.0
            worst_cos = 1.0
            worst_nm = ""
            for nm, r, g in zip(names, gr_ref, gr_cuda):
                assert r is not None and g is not None, f"Missing grad for {nm}"
                _, rel_n, cos = _grad_metrics(r, g)
                el_r = _elem_rel_err(r, g)
                if rel_n > worst_rel:
                    worst_rel = rel_n
                    worst_nm = nm
                worst_elem = max(worst_elem, el_r)
                worst_cos = min(worst_cos, cos)
            print(f"  [T={t_len:3d} {mode_name:24s}] fwd_diff={fwd_diff:.2e} | "
                  f"max_rel_norm={worst_rel:.2e} ({worst_nm}) max_elem_rel={worst_elem:.2e} min_cos={worst_cos:.7f}")
            assert fwd_diff <= 1e-4, f"fwd_diff={fwd_diff}"
            assert worst_rel <= 1e-4 and worst_cos >= 0.99999

    print("=== 3. Repeat Backward Bit-Identity & Stride C in {8, 16, 32} Invariance ===")
    b, t_len = 8, 128
    v_seq = (0.3 * torch.randn(b, t_len, 32, generator=g_cpu)).to(dev).requires_grad_(True)
    v0_seq = (0.3 * torch.randn(b, t_len, 32, generator=g_cpu)).to(dev).requires_grad_(True)
    alpha = torch.sigmoid(torch.randn(b, t_len, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    el = (-1.0 + 0.5 * torch.randn(b, t_len, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    pa = (0.2 * torch.randn(b, t_len, 8, 32, generator=g_cpu)).to(dev).requires_grad_(True)
    route_st = torch.softmax(torch.randn(b, t_len, 8, generator=g_cpu), dim=-1).to(dev).requires_grad_(True)
    valid_blk = torch.ones(b, t_len, dtype=torch.bool, device=dev)
    torus = (0.4 * torch.randn(4, 16, generator=g_cpu)).to(dev).requires_grad_(True)
    rs = (0.2 * torch.randn(4, 32, 32, generator=g_cpu)).to(dev)
    g_roots = (rs - rs.transpose(-1, -2)).detach().requires_grad_(True)
    wq = (0.15 * torch.randn(16, 32, generator=g_cpu)).to(dev).requires_grad_(True)
    wk = (0.15 * torch.randn(16, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    wv = (0.15 * torch.randn(32, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    gam = torch.tensor(0.12, device=dev, requires_grad=True)
    tq = (-2.0 + 0.3 * torch.randn(8, generator=g_cpu)).to(dev).requires_grad_(True)
    ccb = (-0.5 + 0.2 * torch.randn(b, t_len, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    pcb = (0.2 * torch.randn(b, t_len, 8, 32, generator=g_cpu)).to(dev).requires_grad_(True)
    phi = (torch.diag_embed(alpha.detach().cpu()) + 0.08 * torch.randn(b, t_len, 8, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    psi = (0.08 * torch.randn(b, t_len, 8, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    beta = torch.sigmoid(torch.randn(b, t_len, 1, generator=g_cpu)).to(dev).requires_grad_(True)

    inputs_all = (v_seq, v0_seq, el, pa, route_st, torus, g_roots, wq, wk, wv, gam, tq, ccb, pcb, phi, psi, beta)
    out1 = persistent_cabinet_autograd(
        v_seq, v0_seq, alpha, el, pa, route_st, valid_blk, torus, g_roots, wq, wk, wv, gam, tq,
        c_cb=ccb, p_cb=pcb, phi=phi, psi=psi, beta=beta,
        use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_bilinear_coupling=True, ckpt_stride=16,
    )
    w_loss = torch.randn_like(out1[0])
    g_run1 = torch.autograd.grad((out1[0] * w_loss).sum(), inputs_all, retain_graph=True)
    g_run2 = torch.autograd.grad((out1[0] * w_loss).sum(), inputs_all)
    rep_diff = max((a - b_g).abs().max().item() for a, b_g in zip(g_run1, g_run2))
    print(f"  [Repeat Backward Diff] max_abs_diff={rep_diff:.1e}")
    assert rep_diff == 0.0

    # Stride invariance + activation VRAM check across C = 8, 16, 32
    stride_outs = {}
    stride_grads = {}
    stride_vram = {}
    for c_st in (8, 16, 32):
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        base_mem = torch.cuda.memory_allocated(dev)
        o_c = persistent_cabinet_autograd(
            v_seq, v0_seq, alpha, el, pa, route_st, valid_blk, torus, g_roots, wq, wk, wv, gam, tq,
            c_cb=ccb, p_cb=pcb, phi=phi, psi=psi, beta=beta,
            use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_bilinear_coupling=True, ckpt_stride=c_st,
        )
        act_bytes = torch.cuda.memory_allocated(dev) - base_mem
        stride_outs[c_st] = o_c[0].detach()
        stride_grads[c_st] = torch.autograd.grad((o_c[0] * w_loss).sum(), inputs_all)
        stride_vram[c_st] = act_bytes
    for c_st in (8, 32):
        fd = (stride_outs[16] - stride_outs[c_st]).abs().max().item()
        gd = max((a - b_g).abs().max().item() for a, b_g in zip(stride_grads[16], stride_grads[c_st]))
        print(f"  [Stride C={c_st} vs 16] fwd_diff={fd:.1e} bwd_diff={gd:.1e}")
        assert fd == 0.0 and gd <= 1e-6
    print(f"  [Activation Bytes C=8/16/32] {stride_vram[8]} -> {stride_vram[16]} -> {stride_vram[32]}")
    assert stride_vram[8] > stride_vram[16] > stride_vram[32]

    # Seed=22280 IMM-BilinearZeroScaffold T=256 (Law 2 high-sensitivity regression check)
    g280 = torch.Generator(device="cpu").manual_seed(22280)
    b_s, t_s = 4, 256
    vs_280 = (0.3 * torch.randn(b_s, t_s, 32, generator=g280)).to(dev).requires_grad_(True)
    v0_280 = (0.3 * torch.randn(b_s, t_s, 32, generator=g280)).to(dev).requires_grad_(True)
    al_280 = torch.sigmoid(torch.randn(b_s, t_s, 8, generator=g280)).to(dev).requires_grad_(True)
    el_280 = (-1.0 + 0.5 * torch.randn(b_s, t_s, 8, generator=g280)).to(dev).requires_grad_(True)
    pa_280 = (0.2 * torch.randn(b_s, t_s, 8, 32, generator=g280)).to(dev).requires_grad_(True)
    rt_280 = torch.softmax(torch.randn(b_s, t_s, 8, generator=g280), dim=-1).to(dev).requires_grad_(True)
    vb_280 = (torch.rand(b_s, t_s, generator=g280) > 0.12).to(dev)
    vb_280[:, 0] = False
    vb_280[:, -1] = False
    vb_280[:, 2] = True
    tr_280 = (0.4 * torch.randn(4, 16, generator=g280)).to(dev).requires_grad_(True)
    rs_280 = (0.2 * torch.randn(4, 32, 32, generator=g280)).to(dev)
    gr_280 = (rs_280 - rs_280.transpose(-1, -2)).detach().requires_grad_(True)
    wq_280 = (0.15 * torch.randn(16, 32, generator=g280)).to(dev).requires_grad_(True)
    wk_280 = (0.15 * torch.randn(16, 8, generator=g280)).to(dev).requires_grad_(True)
    wv_280 = (0.15 * torch.randn(32, 8, generator=g280)).to(dev).requires_grad_(True)
    gm_280 = torch.tensor(0.12, device=dev, requires_grad=True)
    tq_280 = (-2.0 + 0.3 * torch.randn(8, generator=g280)).to(dev).requires_grad_(True)
    cc_280 = (-0.5 + 0.2 * torch.randn(b_s, t_s, 8, generator=g280)).to(dev).requires_grad_(True)
    pc_280 = (0.2 * torch.randn(b_s, t_s, 8, 32, generator=g280)).to(dev).requires_grad_(True)
    ph_280 = (torch.diag_embed(al_280.detach().cpu()) + 0.08 * torch.randn(b_s, t_s, 8, 8, generator=g280)).to(dev).requires_grad_(True)
    ps_280 = (0.08 * torch.randn(b_s, t_s, 8, 8, generator=g280)).to(dev).requires_grad_(True)
    bt_280 = torch.sigmoid(torch.randn(b_s, t_s, 1, generator=g280)).to(dev).requires_grad_(True)
    out_rf280 = reference_cabinet_rollout(
        vs_280, v0_280, al_280, el_280, pa_280, rt_280, vb_280, tr_280, gr_280,
        wq_280, wk_280, wv_280, gm_280, tq_280, c_cb=cc_280, p_cb=pc_280, phi=ph_280, psi=ps_280, beta=bt_280,
        use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_bilinear_coupling=True, n_iters=1,
    )
    out_cu280 = persistent_cabinet_autograd(
        vs_280, v0_280, al_280, el_280, pa_280, rt_280, vb_280, tr_280, gr_280,
        wq_280, wk_280, wv_280, gm_280, tq_280, c_cb=cc_280, p_cb=pc_280, phi=ph_280, psi=ps_280, beta=bt_280,
        use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_bilinear_coupling=True, n_iters=1, ckpt_stride=16,
    )
    gw_280 = torch.Generator(device="cpu").manual_seed(22500 + 256)
    ws_280 = [(0.2 * torch.randn(o.shape, generator=gw_280)).to(dev) for o in out_rf280[:10]]
    inps_280 = [vs_280, v0_280, el_280, pa_280, rt_280, tr_280, gr_280, cc_280, pc_280, ph_280, ps_280, bt_280, wq_280, wk_280, wv_280, gm_280, tq_280]
    nms_280 = ["v_seq", "v0_seq", "el", "pa", "route_st", "torus", "g_roots", "c_cb", "p_cb", "phi", "psi", "beta", "wq", "wk", "wv", "gamma_attn", "theta_q"]
    gr_r280 = torch.autograd.grad(sum((o * w).sum() for o, w in zip(out_rf280[:10], ws_280)), inps_280)
    gr_c280 = torch.autograd.grad(sum((o * w).sum() for o, w in zip(out_cu280[:10], ws_280)), inps_280)
    w_rel280, w_cos280, w_nm280 = 0.0, 1.0, ""
    for nm, r_t, g_t in zip(nms_280, gr_r280, gr_c280):
        _, rn, cs = _grad_metrics(r_t, g_t)
        if rn > w_rel280:
            w_rel280, w_nm280 = rn, nm
        w_cos280 = min(w_cos280, cs)
    fwd_280 = max((a.float() - b_t.float()).abs().max().item() for a, b_t in zip(out_cu280[:10], out_rf280[:10]))
    print(f"  [T=256 seed=22280 BilinearZeroScaffold] fwd_diff={fwd_280:.2e} | max_rel={w_rel280:.2e} ({w_nm280}) min_cos={w_cos280:.7f}")
    assert fwd_280 <= 1e-4 and w_rel280 <= 1e-4 and w_cos280 >= 0.99999

    # Law 7: torch.no_grad() zero ckpt_buf allocation (B=16, T=4096, C=8 vs C=32 -> 0 B delta)
    b_ng, t_ng = 16, 4096
    ng_peak = {}
    with torch.no_grad():
        v_ng = torch.randn(b_ng, t_ng, D_STATE, device=dev)
        v0_ng = torch.randn(b_ng, t_ng, D_STATE, device=dev)
        al_ng = torch.sigmoid(torch.randn(b_ng, t_ng, K_STAGES, device=dev))
        el_ng = torch.randn(b_ng, t_ng, K_STAGES, device=dev)
        pa_ng = torch.randn(b_ng, t_ng, K_STAGES, D_STATE, device=dev)
        rt_ng = torch.softmax(torch.randn(b_ng, t_ng, K_CAB, device=dev), dim=-1)
        vb_ng = torch.ones(b_ng, t_ng, dtype=torch.bool, device=dev)
        tr_ng = torch.randn(4, 16, device=dev)
        rs_ng = torch.randn(4, D_STATE, D_STATE, device=dev)
        gr_ng = rs_ng - rs_ng.transpose(-1, -2)
        wq_ng = torch.randn(16, D_STATE, device=dev)
        wk_ng = torch.randn(16, K_STAGES, device=dev)
        wv_ng = torch.randn(D_STATE, K_STAGES, device=dev)
        gm_ng = torch.tensor(0.1, device=dev)
        tq_ng = torch.full((K_STAGES,), -3.0, device=dev)
        cc_ng = torch.randn(b_ng, t_ng, K_STAGES, device=dev)
        pc_ng = torch.randn(b_ng, t_ng, K_STAGES, D_STATE, device=dev)
        _ = persistent_cabinet_autograd(v_ng, v0_ng, al_ng, el_ng, pa_ng, rt_ng, vb_ng, tr_ng, gr_ng, wq_ng, wk_ng, wv_ng, gm_ng, tq_ng, c_cb=cc_ng, p_cb=pc_ng, ckpt_stride=8)
        torch.cuda.synchronize(dev)
        for c_st in (8, 32):
            torch.cuda.reset_peak_memory_stats(dev)
            base_ng = torch.cuda.memory_allocated(dev)
            o_ng = persistent_cabinet_autograd(v_ng, v0_ng, al_ng, el_ng, pa_ng, rt_ng, vb_ng, tr_ng, gr_ng, wq_ng, wk_ng, wv_ng, gm_ng, tq_ng, c_cb=cc_ng, p_cb=pc_ng, ckpt_stride=c_st)
            torch.cuda.synchronize(dev)
            ng_peak[f"cab_C{c_st}"] = torch.cuda.max_memory_allocated(dev) - base_ng
            del o_ng

        qk_ng = torch.randn(b_ng, t_ng, D_KV, device=dev)
        kk_ng = torch.randn(b_ng, t_ng, D_KV, device=dev)
        vk_ng = torch.randn(b_ng, t_ng, D_KV, device=dev)
        gk_ng = torch.sigmoid(torch.randn(b_ng, t_ng, 1, device=dev))
        kt0_ng = torch.zeros(b_ng, MAX_M_KV, D_KV, device=dev)
        vt0_ng = torch.zeros(b_ng, MAX_M_KV, D_KV, device=dev)
        f0_ng = torch.zeros(b_ng, MAX_M_KV, device=dev)
        p0_ng = torch.cat([torch.ones(b_ng, 1, device=dev), torch.zeros(b_ng, MAX_M_KV - 1, device=dev)], dim=-1)
        _ = hybrid_kv_ring_autograd(qk_ng, kk_ng, vk_ng, gk_ng, vb_ng, kt0_ng, vt0_ng, f0_ng, p0_ng, ckpt_stride=8)
        torch.cuda.synchronize(dev)
        for c_st in (8, 32):
            torch.cuda.reset_peak_memory_stats(dev)
            base_ng = torch.cuda.memory_allocated(dev)
            o_kv = hybrid_kv_ring_autograd(qk_ng, kk_ng, vk_ng, gk_ng, vb_ng, kt0_ng, vt0_ng, f0_ng, p0_ng, ckpt_stride=c_st)
            torch.cuda.synchronize(dev)
            ng_peak[f"kv_C{c_st}"] = torch.cuda.max_memory_allocated(dev) - base_ng
            del o_kv
    cab_ng_delta = ng_peak["cab_C8"] - ng_peak["cab_C32"]
    kv_ng_delta = ng_peak["kv_C8"] - ng_peak["kv_C32"]
    print(f"  [no_grad B=16 T=4096 C8-C32 VRAM Delta] Cabinet={cab_ng_delta} B, HybridKV={kv_ng_delta} B")
    assert cab_ng_delta == 0 and kv_ng_delta == 0


def _run_speed_smoke(dev: torch.device) -> None:
    print("=== 4. Speed Smoke (T=512, B=16, allow_tf32=False on RTX 3060) ===")
    b, t_len = 16, 512
    g_cpu = torch.Generator(device="cpu").manual_seed(20903)
    v_seq = (0.3 * torch.randn(b, t_len, 32, generator=g_cpu)).to(dev).requires_grad_(True)
    v0_seq = (0.3 * torch.randn(b, t_len, 32, generator=g_cpu)).to(dev).requires_grad_(True)
    alpha = torch.sigmoid(torch.randn(b, t_len, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    el = (-1.0 + 0.5 * torch.randn(b, t_len, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    pa = (0.2 * torch.randn(b, t_len, 8, 32, generator=g_cpu)).to(dev).requires_grad_(True)
    route_st = torch.softmax(torch.randn(b, t_len, 8, generator=g_cpu), dim=-1).to(dev).requires_grad_(True)
    valid_blk = torch.ones(b, t_len, dtype=torch.bool, device=dev)
    torus = (0.4 * torch.randn(4, 16, generator=g_cpu)).to(dev).requires_grad_(True)
    rs = (0.2 * torch.randn(4, 32, 32, generator=g_cpu)).to(dev)
    g_roots = (rs - rs.transpose(-1, -2)).detach().requires_grad_(True)
    wq = (0.15 * torch.randn(16, 32, generator=g_cpu)).to(dev).requires_grad_(True)
    wk = (0.15 * torch.randn(16, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    wv = (0.15 * torch.randn(32, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    gam = torch.tensor(0.12, device=dev, requires_grad=True)
    tq = (-2.0 + 0.3 * torch.randn(8, generator=g_cpu)).to(dev).requires_grad_(True)
    ccb = (-0.5 + 0.2 * torch.randn(b, t_len, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    pcb = (0.2 * torch.randn(b, t_len, 8, 32, generator=g_cpu)).to(dev).requires_grad_(True)
    phi = (torch.diag_embed(alpha.detach().cpu()) + 0.08 * torch.randn(b, t_len, 8, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    psi = (0.08 * torch.randn(b, t_len, 8, 8, generator=g_cpu)).to(dev).requires_grad_(True)
    beta = torch.sigmoid(torch.randn(b, t_len, 1, generator=g_cpu)).to(dev).requires_grad_(True)

    qk = torch.randn(b, t_len, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
    kk = torch.randn(b, t_len, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
    vk = torch.randn(b, t_len, D_KV, generator=g_cpu).to(dev).requires_grad_(True)
    gk = torch.sigmoid(torch.randn(b, t_len, 1, generator=g_cpu)).to(dev).requires_grad_(True)
    kt0 = torch.zeros(b, MAX_M_KV, D_KV, device=dev, requires_grad=True)
    vt0 = torch.zeros(b, MAX_M_KV, D_KV, device=dev, requires_grad=True)
    f0 = torch.zeros(b, MAX_M_KV, device=dev, requires_grad=True)
    p0 = torch.cat([torch.ones(b, 1, device=dev), torch.zeros(b, MAX_M_KV - 1, device=dev)], dim=-1).requires_grad_(True)

    def _run_cuda_step():
        o = persistent_cabinet_autograd(
            v_seq, v0_seq, alpha, el, pa, route_st, valid_blk, torus, g_roots, wq, wk, wv, gam, tq,
            c_cb=ccb, p_cb=pcb, phi=phi, psi=psi, beta=beta,
            use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_bilinear_coupling=True, ckpt_stride=16,
        )
        kv_o = hybrid_kv_ring_autograd(qk, kk, vk, gk, valid_blk, kt0, vt0, f0, p0, ckpt_stride=16)
        loss = o[0].pow(2).mean() + kv_o[0].pow(2).mean()
        loss.backward()

    def _run_ref_step():
        o = reference_cabinet_rollout(
            v_seq, v0_seq, alpha, el, pa, route_st, valid_blk, torus, g_roots, wq, wk, wv, gam, tq,
            c_cb=ccb, p_cb=pcb, phi=phi, psi=psi, beta=beta,
            use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_bilinear_coupling=True,
        )
        kv_o = reference_kv_ring(qk, kk, vk, gk, valid_blk, kt0, vt0, f0, p0)
        loss = o[0].pow(2).mean() + kv_o[0].pow(2).mean()
        loss.backward()

    # Warmup
    _run_cuda_step()
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(5):
        _run_cuda_step()
    torch.cuda.synchronize(dev)
    cuda_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    _run_ref_step()
    torch.cuda.synchronize(dev)
    t1 = time.perf_counter()
    for _ in range(2):
        _run_ref_step()
    torch.cuda.synchronize(dev)
    ref_ms = (time.perf_counter() - t1) * 1000.0 / 2.0

    speedup = ref_ms / cuda_ms
    print(f"  [T=512 Fwd+Bwd] CUDA={cuda_ms:.2f} ms vs EagerRef={ref_ms:.2f} ms -> {speedup:.1f}x speedup")
    assert speedup >= 15.0, f"Speedup {speedup:.2f}x < 15.0x"


if __name__ == "__main__":
    enforce_strict_fp32()
    dev = torch.device("cuda:0")
    print(f"Device: {torch.cuda.get_device_name(dev)}, cap={torch.cuda.get_device_capability(dev)}")
    _run_unit_tests(dev)
    _run_e2e_tests(dev)
    _run_speed_smoke(dev)
    print("ALL_V1_20_AUTOGRAD_CUDA_TESTS_PASSED")

