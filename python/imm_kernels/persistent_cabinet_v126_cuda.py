"""Segment-Checkpointed Multi-Head IEEE FP32 CUDA C++ Kernels for IMM v1.26.

Unifies the J2 Lie-Belief Spine (strictly gated by beta_t, zero 1/8 division,
zero drift at beta_t == 0.0, exact J2 match at beta_t == 1.0) with:
  - Substate B: 8 competitive entity-value slots v_slots[8, 32] + gated readouts.
  - 8-warp (blockDim.x = 256) parallel execution across stage_x[0..8][32]
    for torus and Cayley-Schur Z/Z^T stages, and across v_slots[0..7].
  - Op 2: Bounded 4-slot gated KV micro-ring (R_LOCAL = 4, D_KV = 32,
    MAX_M_KV = 4, 1,184 B/head, 0 B no_grad ckpt).

Strict Governance:
  * Strict IEEE FP32 (allow_tf32=False, zero fast-math flags or intrinsics).
  * NVRTC runtime CUBIN compilation targeting current GPU arch (sm_86 / sm_120).
  * Zero cross-block atomicAdd; deterministic float64 -> float32 reduction.
  * 4 B placeholder ckpt_buf under torch.no_grad().
  * AST zero-scaffold compliant.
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

import torch
import torch.nn.functional as F

try:
    from imm_kernels.persistent_cabinet_snap_cuda import (
        build_schur_buffers,
        persistent_cabinet_snap_autograd,
    )
except ImportError:
    from persistent_cabinet_snap_cuda import (
        build_schur_buffers,
        persistent_cabinet_snap_autograd,
    )

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

D_STATE = 32
K_STAGES = 8
K_CAB = 8
R_LOCAL = 4
D_KV = 32
MAX_M_KV = 4
XATTN_D = 16

PUBLIC_BEAT_CLAIM = False
IS_GENERAL_MODEL = False

_CPP_EXT: Any = None
_MOD_CACHE: dict[tuple[str, str], dict[str, int]] = {}


def enforce_strict_fp32() -> None:
    """Enforce strict IEEE FP32 across CUDA matmul and cuDNN convolutions."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def compute_o1_state_bytes_v126(h_cab: int, l_cab: int = 1) -> int:
    """Return exact O(1) persistent state bytes per token stream for IMM v1.26."""
    return 5953 * int(h_cab) * int(l_cab)


# ==============================================================================
# Pure-PyTorch FP64-Internal Mathematical References (Op 1 & Op 2)
# ==============================================================================


def _ref_torus_generators(torus_theta: torch.Tensor) -> torch.Tensor:
    g = torch.zeros(4, D_STATE, D_STATE, device=torus_theta.device, dtype=torus_theta.dtype)
    for k in range(4):
        for p in range(4):
            idx = 2 * (4 * k + p)
            w = torus_theta[k, 4 * k + p]
            g[k, idx, idx + 1] = -w
            g[k, idx + 1, idx] = w
    return g


def _ref_congruent_decay_beta(
    lam: torch.Tensor,
    theta_q: torch.Tensor,
    beta_t: torch.Tensor,
    lambda_eq: float,
) -> torch.Tensor:
    out_dt = lam.dtype
    lam64 = lam.to(dtype=torch.float64)
    lam_sym = 0.5 * (lam64 + lam64.transpose(-1, -2))
    tq64 = theta_q.to(dtype=torch.float64)
    bt64 = beta_t.to(dtype=torch.float64).view(-1, 1)
    d_q = 0.5 * (1.0 + tq64 * torch.rsqrt(1.0 + tq64 * tq64))
    d_eff = 1.0 - bt64 * (1.0 - d_q.unsqueeze(0))
    lam_pred = d_eff.unsqueeze(1) * lam_sym * d_eff.unsqueeze(2)
    lam_pred = lam_pred + torch.diag_embed((1.0 - d_eff * d_eff) * float(lambda_eq))
    return (0.5 * (lam_pred + lam_pred.transpose(-1, -2))).to(dtype=out_dt)


def _ref_monoid_step_j2(
    v0: torch.Tensor,
    erase_logit: torch.Tensor,
    p_anc: torch.Tensor,
    m: torch.Tensor,
    torus_theta: torch.Tensor,
    g_roots: torch.Tensor,
    w_xattn_q: torch.Tensor,
    w_xattn_k: torch.Tensor,
    w_xattn_v: torch.Tensor,
    gamma_attn: torch.Tensor,
    c_cb: torch.Tensor,
    p_cb: torch.Tensor,
    phi: torch.Tensor,
    psi: torch.Tensor,
    beta: torch.Tensor,
    mu_slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP64-internal reference for the J2 8-stage affine monoid + XAttn."""
    b = v0.shape[0]
    dev, out_dt = v0.device, v0.dtype
    dt = torch.float64
    v0 = v0.to(dtype=dt)
    erase_logit = erase_logit.to(dtype=dt)
    p_anc = p_anc.to(dtype=dt)
    m = m.to(dtype=dt)
    torus_theta = torus_theta.to(dtype=dt)
    g_roots = g_roots.to(dtype=dt)
    w_xattn_q = w_xattn_q.to(dtype=dt)
    w_xattn_k = w_xattn_k.to(dtype=dt)
    w_xattn_v = w_xattn_v.to(dtype=dt)
    gamma_attn = gamma_attn.to(dtype=dt)
    c_cb = c_cb.to(dtype=dt)
    p_cb = p_cb.to(dtype=dt)
    phi = phi.to(dtype=dt)
    psi = psi.to(dtype=dt)
    beta_v = beta.to(dtype=dt).view(b, 1)
    mu_slots = mu_slots.to(dtype=dt)

    gens = torch.cat([_ref_torus_generators(torus_theta), g_roots], dim=0)
    theta = beta_v * torch.bmm(phi, m.unsqueeze(-1)).squeeze(-1)
    sig_e = torch.sigmoid(erase_logit + torch.bmm(psi, m.unsqueeze(-1)).squeeze(-1))
    erase_eff = beta_v * sig_e

    th_m = torch.tanh(m)
    dth_dm = 1.0 - th_m * th_m
    p_eff = p_anc + 0.5 * th_m.unsqueeze(-1) * p_cb
    dp_dm = 0.5 * dth_dm.unsqueeze(-1) * p_cb
    sig_cb = torch.sigmoid(c_cb + (p_eff * p_cb).sum(dim=-1) / 8.0)
    dsig_dp_dot = sig_cb * (1.0 - sig_cb) * (p_cb * dp_dm).sum(dim=-1) / 8.0
    gate_base = 0.25 * sig_cb + 0.75 * (th_m * th_m)
    dgate_dm = 0.25 * dsig_dp_dot + 1.5 * th_m * dth_dm

    rho_eff = erase_eff * gate_base
    c_keep = 1.0 - rho_eff

    eye_d = torch.eye(D_STATE, device=dev, dtype=dt).unsqueeze(0)
    r_mats = []
    a_mats = []
    for k in range(K_STAGES):
        a_k = theta[:, k].view(b, 1, 1) * gens[k].unsqueeze(0)
        a_mats.append(a_k)
        if k >= 4:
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
        if k >= 4:
            a_sq = torch.bmm(a_mats[k], a_mats[k])
            u_k = torch.linalg.solve(eye_d - 0.25 * a_sq, g_rv.unsqueeze(-1)).squeeze(-1)
        else:
            u_k = g_rv
        ek = F.one_hot(torch.tensor(k, device=dev), num_classes=K_STAGES).to(dtype=dt)
        ee_k = erase_eff[:, k : k + 1]
        se_k = sig_e[:, k : k + 1]
        d_rho_k = ee_k * (1.0 - se_k) * psi[:, k, :] * gate_base[:, k : k + 1] + (
            ee_k * dgate_dm[:, k : k + 1]
        ) * ek.unsqueeze(0)
        d_theta_k = beta_v * phi[:, k, :]

        ck_k = c_keep[:, k : k + 1]
        j_upd = (
            ck_k.unsqueeze(-1) * rk_j
            + (ck_k * u_k).unsqueeze(-1) * d_theta_k.unsqueeze(1)
            + (p_eff[:, k] - r_v).unsqueeze(-1) * d_rho_k.unsqueeze(1)
            + (rho_eff[:, k : k + 1] * dp_dm[:, k]).unsqueeze(-1) * ek.view(1, 1, K_STAGES)
        )
        v_upd = ck_k * r_v + rho_eff[:, k : k + 1] * p_eff[:, k]
        if k == 3:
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


def _reference_cabinet_v126_head(
    v_seq: torch.Tensor,
    v0_seq: torch.Tensor,
    v_cand: torch.Tensor,
    alpha: torch.Tensor,
    erase_logit: torch.Tensor,
    p_anc: torch.Tensor,
    route_lie: torch.Tensor,
    r_kv: torch.Tensor,
    q_read: torch.Tensor,
    valid_blk: torch.Tensor,
    torus_theta: torch.Tensor,
    g_roots: torch.Tensor,
    w_xattn_q: torch.Tensor,
    w_xattn_k: torch.Tensor,
    w_xattn_v: torch.Tensor,
    gamma_attn: torch.Tensor,
    theta_q: torch.Tensor,
    c_cb: torch.Tensor,
    p_cb: torch.Tensor,
    phi: torch.Tensor,
    psi: torch.Tensor,
    beta: torch.Tensor,
    init_state: tuple[torch.Tensor, ...] | None = None,
    gamma_prior: float = 0.3,
    lambda_eq: float = 0.30,
    damping: float = 0.02,
) -> tuple[torch.Tensor, ...]:
    del alpha
    b, t_len, _ = v_seq.shape
    dev, dt = v_seq.device, v_seq.dtype
    eye_k = torch.eye(K_STAGES, device=dev, dtype=dt)
    g_eye = float(gamma_prior) * eye_k.view(1, K_STAGES, K_STAGES)

    if init_state is None:
        v_prev = torch.zeros(b, D_STATE, device=dev, dtype=dt)
        jac_prev = torch.zeros(b, D_STATE, K_STAGES, device=dev, dtype=dt)
        lam_last = g_eye.expand(b, K_STAGES, K_STAGES).clone()
        mu_slots = torch.zeros(b, K_CAB, K_STAGES, device=dev, dtype=dt)
        lam_slots = g_eye.unsqueeze(1).expand(b, K_CAB, K_STAGES, K_STAGES).clone()
        v_slots = torch.zeros(b, K_CAB, D_STATE, device=dev, dtype=dt)
        d_prev = torch.zeros(b, K_CAB, device=dev, dtype=dt)
        started = torch.zeros(b, dtype=torch.bool, device=dev)
    else:
        v_prev, jac_prev, lam_last, mu_slots, lam_slots, v_slots, d_prev, started = init_state
        lam_slots = 0.5 * (lam_slots + lam_slots.transpose(-1, -2))
        lam_last = 0.5 * (lam_last + lam_last.transpose(-1, -2))

    zero_mu = torch.zeros(b, K_STAGES, device=dev, dtype=dt)
    eq_diag = torch.full((b, K_STAGES), float(lambda_eq), device=dev, dtype=dt)

    v_hats = []
    v_reads = []
    mu_reads = []
    lam_diag_reads = []

    for t in range(t_len):
        val_t = valid_blk[:, t].to(dtype=torch.bool)
        if not bool(val_t.any()):
            v_hats.append(v_seq[:, t])
            v_reads.append(v_cand[:, t])
            mu_reads.append(zero_mu)
            lam_diag_reads.append(eq_diag)
            continue

        cont = started & val_t
        beta_t = beta[:, t].reshape(b)

        if bool(cont.any()):
            lam_p_raw = torch.einsum("bd,bdkl->bkl", d_prev, lam_slots)
            lam_p_safe = torch.where(cont.view(b, 1, 1), lam_p_raw, g_eye)
            lam_p = _ref_congruent_decay_beta(lam_p_safe, theta_q, beta_t, lambda_eq)

            err = v_seq[:, t] - v_prev
            jtr = beta_t.view(b, 1) * torch.einsum("bdk,bd->bk", jac_prev, err)
            jtj = beta_t.view(b, 1, 1) * torch.einsum("bdk,bdl->bkl", jac_prev, jac_prev)
            lam_upd = 0.5 * ((lam_p + jtj) + (lam_p + jtj).transpose(-1, -2))
            lam_damped = (lam_upd + float(damping) * eye_k.unsqueeze(0)).to(dtype=torch.float64)
            delta = torch.linalg.solve(lam_damped, jtr.to(dtype=torch.float64).unsqueeze(-1)).squeeze(-1).to(dtype=dt)
            mu_slots_upd = mu_slots + d_prev.unsqueeze(-1) * delta.unsqueeze(1)
            lam_slots_upd = lam_slots + d_prev.view(b, K_CAB, 1, 1) * (lam_upd - lam_p_raw).unsqueeze(1)

            mu_slots = torch.where(cont.view(b, 1, 1), mu_slots_upd, mu_slots)
            lam_slots = torch.where(cont.view(b, 1, 1, 1), lam_slots_upd, lam_slots)

        r_t = route_lie[:, t]
        mu_cur = torch.einsum("bd,bdk->bk", r_t, mu_slots)
        lam_cur = torch.einsum("bd,bdkl->bkl", r_t, lam_slots)

        v_hat, jac = _ref_monoid_step_j2(
            v0_seq[:, t],
            erase_logit[:, t],
            p_anc[:, t],
            mu_cur,
            torus_theta,
            g_roots,
            w_xattn_q,
            w_xattn_k,
            w_xattn_v,
            gamma_attn,
            c_cb[:, t],
            p_cb[:, t],
            phi[:, t],
            psi[:, t],
            beta_t,
            mu_slots,
        )

        g_kv = (beta_t.view(b, 1) * r_kv[:, t]).unsqueeze(-1)
        v_slots_cand = (1.0 - g_kv) * v_slots + g_kv * v_cand[:, t].unsqueeze(1)
        v_slots_new = torch.where(val_t.view(b, 1, 1), v_slots_cand, v_slots)

        q_t = q_read[:, t]
        v_read_t = torch.einsum("bs,bsd->bd", q_t, v_slots_new)
        mu_read_t = torch.einsum("bs,bsk->bk", q_t, mu_slots)
        lam_diag_t = torch.einsum("bs,bsk->bk", q_t, torch.diagonal(lam_slots, dim1=-2, dim2=-1))

        v_prev = torch.where(val_t.view(b, 1), v_hat, v_prev)
        jac_prev = torch.where(val_t.view(b, 1, 1), jac, jac_prev)
        lam_last = torch.where(val_t.view(b, 1, 1), lam_cur, lam_last)
        v_slots = v_slots_new
        d_prev = torch.where(val_t.view(b, 1), r_t, d_prev)
        started = started | val_t

        v_hats.append(torch.where(val_t.view(b, 1), v_hat, v_seq[:, t]))
        v_reads.append(torch.where(val_t.view(b, 1), v_read_t, v_cand[:, t]))
        mu_reads.append(torch.where(val_t.view(b, 1), mu_read_t, zero_mu))
        lam_diag_reads.append(torch.where(val_t.view(b, 1), lam_diag_t, eq_diag))

    v_hat_seq = torch.stack(v_hats, dim=1)
    v_read_seq = torch.stack(v_reads, dim=1)
    mu_read_seq = torch.stack(mu_reads, dim=1)
    lam_diag_read_seq = torch.stack(lam_diag_reads, dim=1)
    lam_slots = 0.5 * (lam_slots + lam_slots.transpose(-1, -2))
    lam_last = 0.5 * (lam_last + lam_last.transpose(-1, -2))
    return (
        v_hat_seq,
        v_read_seq,
        mu_read_seq,
        lam_diag_read_seq,
        v_prev,
        jac_prev,
        lam_last,
        mu_slots,
        lam_slots,
        v_slots,
        d_prev,
        started,
    )


def reference_cabinet_v126_rollout(
    v_seq: torch.Tensor,
    v0_seq: torch.Tensor,
    v_cand: torch.Tensor,
    alpha: torch.Tensor,
    erase_logit: torch.Tensor,
    p_anc: torch.Tensor,
    route_lie: torch.Tensor,
    r_kv: torch.Tensor,
    q_read: torch.Tensor,
    valid_blk: torch.Tensor,
    torus_theta: torch.Tensor,
    g_roots: torch.Tensor,
    w_xattn_q: torch.Tensor,
    w_xattn_k: torch.Tensor,
    w_xattn_v: torch.Tensor,
    gamma_attn: torch.Tensor,
    theta_q: torch.Tensor,
    c_cb: torch.Tensor,
    p_cb: torch.Tensor,
    phi: torch.Tensor,
    psi: torch.Tensor,
    beta: torch.Tensor,
    init_state: tuple[torch.Tensor, ...] | None = None,
    gamma_prior: float = 0.3,
    lambda_eq: float = 0.30,
    damping: float = 0.02,
    ckpt_stride: int = 16,
) -> tuple[torch.Tensor, ...]:
    """Pure-PyTorch FP64-internal reference matching PersistentCabinetV126Autograd."""
    del ckpt_stride
    unheaded = v_seq.dim() == 3
    if unheaded:
        h_cab = 1
        v_seq_h = v_seq.unsqueeze(1)
        v0_seq_h = v0_seq.unsqueeze(1)
        v_cand_h = v_cand.unsqueeze(1)
        alpha_h = alpha.unsqueeze(1)
        el_h = erase_logit.unsqueeze(1)
        pa_h = p_anc.unsqueeze(1)
        rt_h = route_lie.unsqueeze(1)
        rkv_h = r_kv.unsqueeze(1)
        qr_h = q_read.unsqueeze(1)
        tor_h = torus_theta.unsqueeze(0)
        gr_h = g_roots.unsqueeze(0)
        wq_h = w_xattn_q.unsqueeze(0)
        wk_h = w_xattn_k.unsqueeze(0)
        wv_h = w_xattn_v.unsqueeze(0)
        gam_h = gamma_attn.reshape(1)
        tq_h = theta_q.unsqueeze(0)
        ccb_h = c_cb.unsqueeze(1)
        pcb_h = p_cb.unsqueeze(1)
        phi_h = phi.unsqueeze(1)
        psi_h = psi.unsqueeze(1)
        beta_h = beta.unsqueeze(1)
        init_h = tuple(x.unsqueeze(1) for x in init_state) if init_state is not None else None
    else:
        h_cab = v_seq.shape[1]
        v_seq_h, v0_seq_h, v_cand_h = v_seq, v0_seq, v_cand
        alpha_h, el_h, pa_h, rt_h, rkv_h, qr_h = alpha, erase_logit, p_anc, route_lie, r_kv, q_read
        tor_h, gr_h, wq_h, wk_h, wv_h, gam_h, tq_h = (
            torus_theta,
            g_roots,
            w_xattn_q,
            w_xattn_k,
            w_xattn_v,
            gamma_attn,
            theta_q,
        )
        ccb_h, pcb_h, phi_h, psi_h, beta_h, init_h = c_cb, p_cb, phi, psi, beta, init_state

    per_head_outs = []
    for h in range(h_cab):
        init_cur = tuple(x[:, h] for x in init_h) if init_h is not None else None
        out_h = _reference_cabinet_v126_head(
            v_seq_h[:, h],
            v0_seq_h[:, h],
            v_cand_h[:, h],
            alpha_h[:, h],
            el_h[:, h],
            pa_h[:, h],
            rt_h[:, h],
            rkv_h[:, h],
            qr_h[:, h],
            valid_blk,
            tor_h[h],
            gr_h[h],
            wq_h[h],
            wk_h[h],
            wv_h[h],
            gam_h[h],
            tq_h[h],
            ccb_h[:, h],
            pcb_h[:, h],
            phi_h[:, h],
            psi_h[:, h],
            beta_h[:, h],
            init_state=init_cur,
            gamma_prior=gamma_prior,
            lambda_eq=lambda_eq,
            damping=damping,
        )
        per_head_outs.append(out_h)

    stacked = tuple(torch.stack([per_head_outs[h][idx] for h in range(h_cab)], dim=1) for idx in range(12))
    if unheaded:
        return tuple(x.squeeze(1) for x in stacked)
    return stacked


def _reference_micro_ring_head(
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


def reference_micro_ring_v126(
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
    """Pure-PyTorch FP32 reference for MicroRingV126Autograd (3D or 4D, R_LOCAL=4)."""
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
    out, kt, vt, fl, pt = _reference_micro_ring_head(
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
# CUDA C++ Kernel Source (Strict IEEE FP32, NVRTC, 8-Warp Parallel, v1.26)
# ==============================================================================

_CUDA_V126_SRC = r"""
#define D_STATE 32
#define K_STAGES 8
#define K_CAB 8
#define R_LOCAL 4
#define D_KV 32
#define MAX_M_KV 4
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

__device__ __forceinline__ float dev_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ------------------------------------------------------------------------------
// 8x8 Cholesky (FP64 internal), Solve, and Beta-Gated Congruent Decay
// ------------------------------------------------------------------------------

__device__ __forceinline__ void warp_chol8(const float A[8][8], float L[8][8], int lane) {
    if (lane < 8) {
        #pragma unroll
        for (int c = 0; c < 8; ++c) L[lane][c] = 0.0f;
    }
    __syncwarp(0xffffffffu);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        double inv_ljj_0 = 0.0;
        if (lane == 0) {
            double s = (double)A[j][j];
            #pragma unroll
            for (int p = 0; p < j; ++p) {
                double v = (double)L[j][p];
                s -= v * v;
            }
            double s_safe = (s > 1e-12) ? s : 1e-12;
            double ljj_0 = sqrt(s_safe);
            L[j][j] = (float)ljj_0;
            inv_ljj_0 = 1.0 / ljj_0;
        }
        double inv_ljj = __shfl_sync(0xffffffffu, inv_ljj_0, 0);
        if (lane > j && lane < 8) {
            double s = (double)A[lane][j];
            #pragma unroll
            for (int p = 0; p < j; ++p) s -= (double)L[lane][p] * (double)L[j][p];
            L[lane][j] = (float)(s * inv_ljj);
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
    double inv_d = (lane < 8) ? (1.0 / (double)L[lane][lane]) : 0.0;
    double inv_arr[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) inv_arr[i] = __shfl_sync(0xffffffffu, inv_d, i);
    if (lane == 0) {
        double y[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            double s = (double)b[i];
            #pragma unroll
            for (int p = 0; p < i; ++p) s -= (double)L[i][p] * y[p];
            y[i] = s * inv_arr[i];
        }
        double xr[8];
        #pragma unroll
        for (int i = 7; i >= 0; --i) {
            double s = y[i];
            #pragma unroll
            for (int p = i + 1; p < 8; ++p) s -= (double)L[p][i] * xr[p];
            xr[i] = s * inv_arr[i];
            x[i] = (float)xr[i];
        }
    }
    __syncwarp(0xffffffffu);
}

__device__ __forceinline__ void warp_congruent_beta_fwd(
    const float lam_in[8][8],
    const float* theta_q,
    float beta_t,
    float lambda_eq,
    float lam_out[8][8],
    int lane
) {
    double deff_self = 0.0;
    if (lane < 8) {
        double tq = (double)theta_q[lane];
        double d_q = 0.5 * (1.0 + tq * rsqrt(1.0 + tq * tq));
        deff_self = 1.0 - (double)beta_t * (1.0 - d_q);
    }
    double deff_arr[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) deff_arr[j] = __shfl_sync(0xffffffffu, deff_self, j);
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            double l_sym = 0.5 * ((double)lam_in[lane][j] + (double)lam_in[j][lane]);
            double v = deff_self * l_sym * deff_arr[j];
            if (lane == j) v += (1.0 - deff_self * deff_self) * (double)lambda_eq;
            lam_out[lane][j] = (float)v;
        }
    }
    __syncwarp(0xffffffffu);
}

__device__ __forceinline__ void warp_congruent_beta_bwd(
    const float lam_in[8][8],
    const float d_lam_out[8][8],
    const float* __restrict__ theta_q,
    float beta_t,
    float lambda_eq,
    float d_lam_in[8][8],
    float* __restrict__ d_theta_q,
    float& d_beta_t,
    int lane
) {
    float tq = (lane < 8) ? __ldg(&theta_q[lane]) : 0.0f;
    float r_inv = (lane < 8) ? rsqrtf(1.0f + tq * tq) : 0.0f;
    float d_q = (lane < 8) ? (0.5f * (1.0f + tq * r_inv)) : 0.0f;
    float deff_self = (lane < 8) ? (1.0f - beta_t * (1.0f - d_q)) : 0.0f;
    float deff_arr[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) deff_arr[j] = __shfl_sync(0xffffffffu, deff_self, j);
    float g_deff = 0.0f;
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float g_sym = 0.5f * (d_lam_out[lane][j] + d_lam_out[j][lane]);
            float l_sym = 0.5f * (lam_in[lane][j] + lam_in[j][lane]);
            d_lam_in[lane][j] = deff_self * deff_arr[j] * g_sym;
            g_deff += 2.0f * g_sym * l_sym * deff_arr[j];
        }
        g_deff -= 2.0f * deff_self * lambda_eq * d_lam_out[lane][lane];
        d_theta_q[lane] += g_deff * beta_t * (0.5f * r_inv * r_inv * r_inv);
    }
    float db_part = (lane < 8) ? (g_deff * (d_q - 1.0f)) : 0.0f;
    float db_sum = warp_sum32(db_part);
    if (lane == 0) d_beta_t += db_sum;
    __syncwarp(0xffffffffu);
}

// ------------------------------------------------------------------------------
// Mid-Trunk Cross-Attention: 8-Warp Forward + Warp-0 Backward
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

__device__ __forceinline__ void xattn_fwd_8warp(
    float x_sh[9][32],
    const float mu_slots[8][8],
    const float* w_q,
    const float* w_k,
    const float* w_v,
    float gamma_attn,
    float* x_scr,
    int tid
) {
    int warp = tid >> 5;
    int lane = tid & 31;
    float (*k_proj)[16] = reinterpret_cast<float (*)[16]>(x_scr);
    float (*v_proj)[32] = reinterpret_cast<float (*)[32]>(x_scr + 128);
    float* q_vec = x_scr + 768;
    float* kbar = x_scr + 784;
    float* attn_w = x_scr + 832;

    if (warp == 0 && lane < 16) {
        float acc = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < 32; ++d) acc = fmaf(w_q[lane * 32 + d], x_sh[0][d], acc);
        q_vec[lane] = acc;
    }
    if (warp == 1 && lane < 8) {
        int j = lane;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            float acc = 0.0f;
            #pragma unroll
            for (int l = 0; l < 8; ++l) acc = fmaf(w_k[d * 8 + l], mu_slots[j][l], acc);
            k_proj[j][d] = acc;
        }
    }
    {
        int j = warp;
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc = fmaf(w_v[lane * 8 + l], mu_slots[j][l], acc);
        v_proj[j][lane] = acc;
    }
    __syncthreads();

    if (warp == 0) {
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
        float ctx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ctx = fmaf(attn_w[j], v_proj[j][lane], ctx);
        x_sh[0][lane] += gamma_attn * ctx;
    }
    __syncthreads();

    {
        int c = 1 + warp;
        float dq_d = 0.0f;
        if (lane < 16) {
            #pragma unroll 4
            for (int d = 0; d < 32; ++d) dq_d = fmaf(w_q[lane * 32 + d], x_sh[c][d], dq_d);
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
    __syncthreads();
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
// J2 8-Stage Affine Monoid + Cayley Schur: 8-Warp Fwd & Warp-0 Fwd/Bwd
// ------------------------------------------------------------------------------

__device__ __forceinline__ void monoid_stage_eval_params_j2(
    int k,
    const float m_vec[8],
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    float beta_t,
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

    float pak = __ldg(&p_anc[k * D_STATE + lane]);
    float th = tanhf(mk);
    float dth = 1.0f - th * th;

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

    rho_k = ek * gate_base;
    c_k = 1.0f - rho_k;
    float deg = ek * (1.0f - sig_e);
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        float pskl = __ldg(&psi[k * 8 + l]);
        drho[l] = deg * pskl * gate_base + ((l == k) ? (ek * dgate) : 0.0f);
    }
}

__device__ __forceinline__ void monoid_stage_eval_params_j2_warp(
    int k,
    const float m_vec[8],
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    float beta_t,
    int warp,
    int lane,
    float& thk,
    float& dtheta_w,
    float& p_eff,
    float& dp,
    float& rho_k,
    float& c_k,
    float& drho_w
) {
    float mk = m_vec[k];
    float ph_dot = 0.0f;
    float ps_dot = 0.0f;
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        float ml = m_vec[l];
        ph_dot = fmaf(__ldg(&phi[k * 8 + l]), ml, ph_dot);
        ps_dot = fmaf(__ldg(&psi[k * 8 + l]), ml, ps_dot);
    }
    thk = beta_t * ph_dot;
    dtheta_w = beta_t * __ldg(&phi[k * 8 + warp]);
    float sig_e = dev_sigmoid(__ldg(&erase_logit[k]) + ps_dot);
    float ek = beta_t * sig_e;

    float pak = __ldg(&p_anc[k * D_STATE + lane]);
    float th = tanhf(mk);
    float dth = 1.0f - th * th;

    float ccb = __ldg(&c_cb[k]);
    float pcb = __ldg(&p_cb[k * D_STATE + lane]);
    p_eff = pak + 0.5f * th * pcb;
    dp = 0.5f * dth * pcb;
    float dot_p_pcb = warp_sum32(p_eff * pcb);
    float d_dot = warp_sum32(pcb * dp) * 0.125f;
    float sig_c = dev_sigmoid(ccb + dot_p_pcb * 0.125f);
    float dsig = sig_c * (1.0f - sig_c) * d_dot;
    float gate_base = 0.25f * sig_c + 0.75f * (th * th);
    float dgate = 0.25f * dsig + 1.5f * th * dth;

    rho_k = ek * gate_base;
    c_k = 1.0f - rho_k;
    float deg = ek * (1.0f - sig_e);
    drho_w = deg * __ldg(&psi[k * 8 + warp]) * gate_base + ((warp == k) ? (ek * dgate) : 0.0f);
}

__device__ __forceinline__ void monoid_stage_fwd_one_8warp(
    int k,
    float x_sh[9][32],
    float scr_ry[9][32],
    float scr_rv[32],
    float scr_tyv[32],
    float scr_uk[32],
    const float m_vec[8],
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    float beta_t,
    const float* torus_theta,
    const float* root_z,
    const float* root_w,
    int z_stride,
    int tid
) {
    int warp = tid >> 5;
    int lane = tid & 31;
    float thk, dtheta_w, p_eff, dp, rho_k, c_k, drho_w;
    monoid_stage_eval_params_j2_warp(
        k, m_vec, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta_t, warp, lane,
        thk, dtheta_w, p_eff, dp, rho_k, c_k, drho_w
    );

    const int hd = lane >> 1;
    const int is_odd = lane & 1;

    if (k < 4) {
        int in_band = (hd >= 4 * k && hd < 4 * k + 4);
        float tw = in_band ? torus_theta[k * 16 + hd] : 0.0f;
        float ang = thk * tw;
        float ca = cosf(ang);
        float sa = sinf(ang);

        float val = x_sh[warp][lane];
        float valp = __shfl_xor_sync(0xffffffffu, val, 1);
        float r_col = is_odd ? (sa * valp + ca * val) : (ca * val - sa * valp);
        if (warp == 0) {
            scr_rv[lane] = r_col;
            float rvp = __shfl_xor_sync(0xffffffffu, r_col, 1);
            scr_uk[lane] = is_odd ? (tw * rvp) : (-tw * rvp);
        } else {
            scr_ry[warp][lane] = r_col;
        }
        if (warp == 7) {
            float v8 = x_sh[8][lane];
            float v8p = __shfl_xor_sync(0xffffffffu, v8, 1);
            scr_ry[8][lane] = is_odd ? (sa * v8p + ca * v8) : (ca * v8 - sa * v8p);
        }
        __syncthreads();

        float rv = scr_rv[lane];
        float uk = scr_uk[lane];
        float rj_w = scr_ry[1 + warp][lane];
        x_sh[1 + warp][lane] = c_k * rj_w + c_k * dtheta_w * uk + (p_eff - rv) * drho_w + ((warp == k) ? (rho_k * dp) : 0.0f);
        if (warp == 0) {
            x_sh[0][lane] = c_k * rv + rho_k * p_eff;
        }
        __syncthreads();
    } else {
        int jr = k - 4;
        const float* Z = root_z + jr * 32 * z_stride;
        float rw = root_w[jr * 16 + hd];
        float ang = thk * rw;
        float u = 0.5f * ang;
        float inv = 1.0f / (1.0f + u * u);
        float ca = (1.0f - u * u) * inv;
        float sa = 2.0f * u * inv;
        float rw_eff = rw * inv;

        // Pass 1: y = Z^T @ x_sh[0..8] + 2x2 Cayley rotation
        if (warp < 7) {
            float yc = 0.0f;
            #pragma unroll
            for (int row = 0; row < 32; row += 4) {
                float z0 = Z[(row + 0) * z_stride + lane];
                float z1 = Z[(row + 1) * z_stride + lane];
                float z2 = Z[(row + 2) * z_stride + lane];
                float z3 = Z[(row + 3) * z_stride + lane];
                float4 xv = *reinterpret_cast<const float4*>(&x_sh[warp][row]);
                yc = fmaf(z0, xv.x, yc);
                yc = fmaf(z1, xv.y, yc);
                yc = fmaf(z2, xv.z, yc);
                yc = fmaf(z3, xv.w, yc);
            }
            float ycp = __shfl_xor_sync(0xffffffffu, yc, 1);
            float ryc = is_odd ? (-sa * ycp + ca * yc) : (ca * yc + sa * ycp);
            scr_ry[warp][lane] = ryc;
            if (warp == 0) {
                float ryvp = __shfl_xor_sync(0xffffffffu, ryc, 1);
                scr_tyv[lane] = is_odd ? (-rw_eff * ryvp) : (rw_eff * ryvp);
            }
        } else {
            float y7 = 0.0f;
            float y8 = 0.0f;
            #pragma unroll
            for (int row = 0; row < 32; row += 4) {
                float z0 = Z[(row + 0) * z_stride + lane];
                float z1 = Z[(row + 1) * z_stride + lane];
                float z2 = Z[(row + 2) * z_stride + lane];
                float z3 = Z[(row + 3) * z_stride + lane];
                float4 xv7 = *reinterpret_cast<const float4*>(&x_sh[7][row]);
                float4 xv8 = *reinterpret_cast<const float4*>(&x_sh[8][row]);
                y7 = fmaf(z0, xv7.x, y7);
                y7 = fmaf(z1, xv7.y, y7);
                y7 = fmaf(z2, xv7.z, y7);
                y7 = fmaf(z3, xv7.w, y7);
                y8 = fmaf(z0, xv8.x, y8);
                y8 = fmaf(z1, xv8.y, y8);
                y8 = fmaf(z2, xv8.z, y8);
                y8 = fmaf(z3, xv8.w, y8);
            }
            float y7p = __shfl_xor_sync(0xffffffffu, y7, 1);
            float y8p = __shfl_xor_sync(0xffffffffu, y8, 1);
            scr_ry[7][lane] = is_odd ? (-sa * y7p + ca * y7) : (ca * y7 + sa * y7p);
            scr_ry[8][lane] = is_odd ? (-sa * y8p + ca * y8) : (ca * y8 + sa * y8p);
        }
        __syncthreads();

        // Pass 2: Z @ scr_ry[0..8] & Z @ scr_tyv
        if (warp < 6) {
            float out_c = 0.0f;
            #pragma unroll
            for (int col = 0; col < 32; col += 4) {
                float z0 = Z[lane * z_stride + col + 0];
                float z1 = Z[lane * z_stride + col + 1];
                float z2 = Z[lane * z_stride + col + 2];
                float z3 = Z[lane * z_stride + col + 3];
                float4 yv4 = *reinterpret_cast<const float4*>(&scr_ry[warp][col]);
                out_c = fmaf(z0, yv4.x, out_c);
                out_c = fmaf(z1, yv4.y, out_c);
                out_c = fmaf(z2, yv4.z, out_c);
                out_c = fmaf(z3, yv4.w, out_c);
            }
            if (warp == 0) scr_rv[lane] = out_c;
            else x_sh[warp][lane] = out_c;
        } else if (warp == 6) {
            float out6 = 0.0f;
            float out7 = 0.0f;
            #pragma unroll
            for (int col = 0; col < 32; col += 4) {
                float z0 = Z[lane * z_stride + col + 0];
                float z1 = Z[lane * z_stride + col + 1];
                float z2 = Z[lane * z_stride + col + 2];
                float z3 = Z[lane * z_stride + col + 3];
                float4 yv6 = *reinterpret_cast<const float4*>(&scr_ry[6][col]);
                float4 yv7 = *reinterpret_cast<const float4*>(&scr_ry[7][col]);
                out6 = fmaf(z0, yv6.x, out6);
                out6 = fmaf(z1, yv6.y, out6);
                out6 = fmaf(z2, yv6.z, out6);
                out6 = fmaf(z3, yv6.w, out6);
                out7 = fmaf(z0, yv7.x, out7);
                out7 = fmaf(z1, yv7.y, out7);
                out7 = fmaf(z2, yv7.z, out7);
                out7 = fmaf(z3, yv7.w, out7);
            }
            x_sh[6][lane] = out6;
            x_sh[7][lane] = out7;
        } else {
            float out8 = 0.0f;
            float outu = 0.0f;
            #pragma unroll
            for (int col = 0; col < 32; col += 4) {
                float z0 = Z[lane * z_stride + col + 0];
                float z1 = Z[lane * z_stride + col + 1];
                float z2 = Z[lane * z_stride + col + 2];
                float z3 = Z[lane * z_stride + col + 3];
                float4 yv8 = *reinterpret_cast<const float4*>(&scr_ry[8][col]);
                float4 tv4 = *reinterpret_cast<const float4*>(&scr_tyv[col]);
                out8 = fmaf(z0, yv8.x, out8);
                out8 = fmaf(z1, yv8.y, out8);
                out8 = fmaf(z2, yv8.z, out8);
                out8 = fmaf(z3, yv8.w, out8);
                outu = fmaf(z0, tv4.x, outu);
                outu = fmaf(z1, tv4.y, outu);
                outu = fmaf(z2, tv4.z, outu);
                outu = fmaf(z3, tv4.w, outu);
            }
            x_sh[8][lane] = out8;
            scr_uk[lane] = outu;
        }
        __syncthreads();

        // Pass 3: Affine update
        float rv = scr_rv[lane];
        float uk = scr_uk[lane];
        float rj_w = x_sh[1 + warp][lane];
        x_sh[1 + warp][lane] = c_k * rj_w + c_k * dtheta_w * uk + (p_eff - rv) * drho_w + ((warp == k) ? (rho_k * dp) : 0.0f);
        if (warp == 0) {
            x_sh[0][lane] = c_k * rv + rho_k * p_eff;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void monoid_stage_fwd_one_warp0(
    int k,
    float x_sh[9][32],
    const float m_vec[8],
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
    int lane
) {
    float thk, dtheta[8], sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho[8];
    monoid_stage_eval_params_j2(
        k, m_vec, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta_t, lane,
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
        float u = 0.5f * ang;
        float inv = 1.0f / (1.0f + u * u);
        float ca = (1.0f - u * u) * inv;
        float sa = 2.0f * u * inv;
        float rw_eff = rw * inv;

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

__device__ __forceinline__ void warp_xattn_fwd_warp0(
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

__device__ __forceinline__ void monoid_stage_bwd_one_j2(
    int k,
    const float x_in[9][32],
    float d_x[9][32],
    float scr_x[9][32],
    const float m_vec[8],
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
    float d_m[8],
    float* __restrict__ d_erase_logit,
    float* __restrict__ d_p_anc,
    float* __restrict__ d_c_cb,
    float* __restrict__ d_p_cb,
    float* __restrict__ d_phi,
    float* __restrict__ d_psi,
    float& d_beta_t,
    float* __restrict__ d_torus_theta,
    float* __restrict__ d_B_schur,
    int lane
) {
    float thk, dtheta[8], sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho[8];
    monoid_stage_eval_params_j2(
        k, m_vec, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta_t, lane,
        thk, dtheta, sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho
    );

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
        float u = 0.5f * ang;
        float inv = 1.0f / (1.0f + u * u);
        float ca = (1.0f - u * u) * inv;
        float sa = 2.0f * u * inv;
        float rw_eff = rw * inv;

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
        float u = 0.5f * ang;
        float inv = 1.0f / (1.0f + u * u);
        float ca = (1.0f - u * u) * inv;
        float sa = 2.0f * u * inv;
        float rw_eff = rw * inv;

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
        float dthk_lane = -0.5f * thk * rw * rw * inv * (d_tyv * tyv_lane);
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

    {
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
    }

    float d_ek = gate_base * d_rho_k + dgate * d_drho[k];
    float d_gb = ek * d_rho_k;
    float d_dgb = ek * d_drho[k];
    {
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
    }

    float mk = m_vec[k];
    float th = tanhf(mk);
    float dth = 1.0f - th * th;
    {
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
    }
    __syncwarp(0xffffffffu);
}

// ------------------------------------------------------------------------------
// Op 1: Persistent Multi-Head v1.26 Forward + Backward Kernels (256 threads)
// ------------------------------------------------------------------------------

struct alignas(16) StateCkptV126 {
    float mu_slots[8][8];       // 256 B
    float lam_slots[8][36];     // 1152 B
    float v_slots[8][32];       // 1024 B
    float v_prev[32];           // 128 B
    float jac_prev[32][8];      // 1024 B
    float d_prev[8];            // 32 B
    float lam_last[36];         // 144 B
    int started;                // 4 B
    int pad[3];                 // 12 B -> 3776 B (944 floats)
};

struct alignas(16) FwdSharedV126 {
    StateCkptV126 cur;
    float lam_p_raw[8][8];
    float lam_p[8][8];
    float lam_upd[8][8];
    float L[8][8];
    float P[8][8];
    float tmp[8][8];
    float mu_cur[8];
    float delta[8];
    float rhs[8];
    float r_t[8];
    float q_t[8];
    float r_kv_t[8];
    float stage_x[9][32];
    float Z[4][32][33];
    float torus[64];
    float rw[64];
    float wq[512];
    float wk[128];
    float wv[256];
    float tq[8];
    union {
        struct {
            float scr_ry[9][32];
            float scr_rv[32];
            float scr_tyv[32];
            float scr_uk[32];
        } p;
        float xattn_scr[856];
    } ws;
};

__device__ __forceinline__ void eval_phase1_v126(
    int bt_idx,
    float beta_t,
    float lambda_eq,
    float damping,
    const float* __restrict__ v_seq,
    const float* theta_q,
    const float lam_slots[8][36],
    const float v_prev[32],
    const float jac_prev[32][8],
    const float d_prev[8],
    float lam_p_raw[8][8],
    float lam_p[8][8],
    float lam_upd[8][8],
    float L_buf[8][8],
    float P_buf[8][8],
    float tmp_buf[8][8],
    float delta[8],
    float rhs[8],
    int tid
) {
    int warp = tid >> 5;
    int lane = tid & 31;

    if (tid < 36) {
        int r, c;
        sym_rc(tid, r, c);
        float acc = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) acc = fmaf(d_prev[d], lam_slots[d][tid], acc);
        lam_p_raw[r][c] = acc;
        lam_p_raw[c][r] = acc;
    }
    __syncthreads();

    if (warp == 0) {
        warp_congruent_beta_fwd(lam_p_raw, theta_q, beta_t, lambda_eq, lam_p, lane);
    }
    __syncthreads();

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
}

__device__ __forceinline__ void save_ckpt_v126(const StateCkptV126& src, StateCkptV126* dst, int tid) {
    const float* sp = reinterpret_cast<const float*>(&src);
    float* dp = reinterpret_cast<float*>(dst);
    int n_words = (int)(sizeof(StateCkptV126) / sizeof(float));
    for (int idx = tid; idx < n_words; idx += 256) dp[idx] = sp[idx];
}

__device__ __forceinline__ void load_ckpt_v126(const StateCkptV126* src, StateCkptV126& dst, int tid) {
    const float* sp = reinterpret_cast<const float*>(src);
    float* dp = reinterpret_cast<float*>(&dst);
    int n_words = (int)(sizeof(StateCkptV126) / sizeof(float));
    for (int idx = tid; idx < n_words; idx += 256) dp[idx] = sp[idx];
}

extern "C" __global__ void cabinet_v126_fwd_kernel(
    int B, int H_cab, int T, int ckpt_stride, int num_chunks,
    int has_init_state, int save_ckpt_flag,
    float gamma_prior, float lambda_eq, float damping,
    const float* __restrict__ v_seq,
    const float* __restrict__ v0_seq,
    const float* __restrict__ v_cand,
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    const float* __restrict__ beta,
    const float* __restrict__ route_lie,
    const float* __restrict__ r_kv,
    const float* __restrict__ q_read,
    const unsigned char* __restrict__ valid_blk,
    const float* __restrict__ torus_theta,
    const float* __restrict__ root_z,
    const float* __restrict__ root_w,
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    const float* __restrict__ gamma_attn_arr,
    const float* __restrict__ theta_q,
    const float* __restrict__ v_prev_0,
    const float* __restrict__ jac_prev_0,
    const float* __restrict__ lam_last_0,
    const float* __restrict__ mu_slots_0,
    const float* __restrict__ lam_slots_0,
    const float* __restrict__ v_slots_0,
    const float* __restrict__ d_prev_0,
    const unsigned char* __restrict__ started_0,
    float* __restrict__ v_hat_seq,
    float* __restrict__ v_read_seq,
    float* __restrict__ mu_read_seq,
    float* __restrict__ lam_diag_read_seq,
    float* __restrict__ v_prev_T,
    float* __restrict__ jac_prev_T,
    float* __restrict__ lam_last_T,
    float* __restrict__ mu_slots_T,
    float* __restrict__ lam_slots_T,
    float* __restrict__ v_slots_T,
    float* __restrict__ d_prev_T,
    unsigned char* __restrict__ started_T,
    int* __restrict__ last_valid_t_out,
    StateCkptV126* __restrict__ ckpt_buf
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

    __shared__ FwdSharedV126 S;
    int last_valid_t = -1;

    for (int idx = tid; idx < 4096; idx += 256) {
        int jr = idx >> 10;
        int rem = idx & 1023;
        S.Z[jr][rem >> 5][rem & 31] = root_z_h[idx];
    }
    if (tid < 64) {
        S.torus[tid] = torus_h[tid];
        S.rw[tid] = root_w_h[tid];
    }
    for (int idx = tid; idx < 512; idx += 256) S.wq[idx] = w_q_h[idx];
    if (tid < 128) S.wk[tid] = w_k_h[tid];
    S.wv[tid] = w_v_h[tid];
    if (tid < 8) S.tq[tid] = theta_q_h[tid];

    if (!has_init_state) {
        if (tid < 64) S.cur.mu_slots[tid >> 3][tid & 7] = 0.0f;
        for (int idx = tid; idx < 8 * 36; idx += 256) {
            int d = idx / 36, s = idx % 36, r, c;
            sym_rc(s, r, c);
            S.cur.lam_slots[d][s] = (r == c) ? gamma_prior : 0.0f;
        }
        S.cur.v_slots[warp][lane] = 0.0f;
        if (tid < 32) S.cur.v_prev[tid] = 0.0f;
        S.cur.jac_prev[tid >> 3][tid & 7] = 0.0f;
        if (tid < 8) S.cur.d_prev[tid] = 0.0f;
        if (tid < 36) {
            int r, c;
            sym_rc(tid, r, c);
            S.cur.lam_last[tid] = (r == c) ? gamma_prior : 0.0f;
        }
        if (tid == 0) S.cur.started = 0;
    } else {
        if (tid < 64) S.cur.mu_slots[tid >> 3][tid & 7] = mu_slots_0[bh * 64 + tid];
        for (int idx = tid; idx < 8 * 36; idx += 256) {
            int d = idx / 36, s = idx % 36, r, c;
            sym_rc(s, r, c);
            int base = bh * 512 + d * 64;
            S.cur.lam_slots[d][s] = 0.5f * (lam_slots_0[base + r * 8 + c] + lam_slots_0[base + c * 8 + r]);
        }
        S.cur.v_slots[warp][lane] = v_slots_0[bh * 256 + tid];
        if (tid < 32) S.cur.v_prev[tid] = v_prev_0[bh * 32 + tid];
        S.cur.jac_prev[tid >> 3][tid & 7] = jac_prev_0[bh * 256 + tid];
        if (tid < 8) S.cur.d_prev[tid] = d_prev_0[bh * 8 + tid];
        if (tid < 36) {
            int r, c;
            sym_rc(tid, r, c);
            S.cur.lam_last[tid] = 0.5f * (lam_last_0[bh * 64 + r * 8 + c] + lam_last_0[bh * 64 + c * 8 + r]);
        }
        if (tid == 0) S.cur.started = (started_0[bh] != 0) ? 1 : 0;
    }
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        if (save_ckpt_flag && (t % ckpt_stride) == 0) {
            save_ckpt_v126(S.cur, &ckpt_buf[bh * num_chunks + (t / ckpt_stride)], tid);
        }
        __syncthreads();

        int bt_idx = bh * T + t;
        int val = (valid_blk[b * T + t] != 0) ? 1 : 0;
        if (!val) {
            if (tid < 32) {
                v_hat_seq[bt_idx * 32 + tid] = v_seq[bt_idx * 32 + tid];
                v_read_seq[bt_idx * 32 + tid] = v_cand[bt_idx * 32 + tid];
            }
            if (tid < 8) {
                mu_read_seq[bt_idx * 8 + tid] = 0.0f;
                lam_diag_read_seq[bt_idx * 8 + tid] = lambda_eq;
            }
            __syncthreads();
            continue;
        }

        float beta_t = beta[bt_idx];
        if (S.cur.started) {
            eval_phase1_v126(
                bt_idx, beta_t, lambda_eq, damping,
                v_seq, S.tq, S.cur.lam_slots, S.cur.v_prev, S.cur.jac_prev, S.cur.d_prev,
                S.lam_p_raw, S.lam_p, S.lam_upd, S.L, S.P, S.tmp, S.delta, S.rhs, tid
            );
            if (tid < 64) {
                int d = tid >> 3, k = tid & 7;
                S.cur.mu_slots[d][k] += S.cur.d_prev[d] * S.delta[k];
            }
            for (int idx = tid; idx < 8 * 36; idx += 256) {
                int d = idx / 36, s = idx % 36, r, c;
                sym_rc(s, r, c);
                S.cur.lam_slots[d][s] += S.cur.d_prev[d] * (S.lam_upd[r][c] - S.lam_p_raw[r][c]);
            }
            __syncthreads();
        }

        if (tid < 8) {
            S.r_t[tid] = route_lie[bt_idx * 8 + tid];
            S.q_t[tid] = q_read[bt_idx * 8 + tid];
            S.r_kv_t[tid] = r_kv[bt_idx * 8 + tid];
        }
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

        // Substate B update (Warps 0..7 -> slots 0..7) + mu_read / lam_diag_read in parallel
        {
            float g_kv_s = beta_t * S.r_kv_t[warp];
            float v_old = S.cur.v_slots[warp][lane];
            float vc = v_cand[bt_idx * 32 + lane];
            float v_new = (1.0f - g_kv_s) * v_old + g_kv_s * vc;
            S.cur.v_slots[warp][lane] = v_new;
            S.ws.p.scr_ry[warp][lane] = S.q_t[warp] * v_new;
        }
        if (warp == 1 && lane < 8) {
            float mr = 0.0f;
            int si = sym_idx(lane, lane);
            float lr = 0.0f;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                float qs = S.q_t[s];
                mr = fmaf(qs, S.cur.mu_slots[s][lane], mr);
                lr = fmaf(qs, S.cur.lam_slots[s][si], lr);
            }
            mu_read_seq[bt_idx * 8 + lane] = mr;
            lam_diag_read_seq[bt_idx * 8 + lane] = lr;
        }
        if (tid < 32) {
            S.stage_x[0][tid] = v0_seq[bt_idx * 32 + tid];
        } else {
            S.stage_x[1 + (warp - 1)][lane] = 0.0f;
        }
        if (warp == 0) S.stage_x[8][lane] = 0.0f;
        __syncthreads();

        // Emit v_read_seq while running stage 0..7
        if (warp == 0) {
            float vr = 0.0f;
            #pragma unroll
            for (int s = 0; s < 8; ++s) vr += S.ws.p.scr_ry[s][lane];
            v_read_seq[bt_idx * 32 + lane] = vr;
        }

        for (int k = 0; k < 8; ++k) {
            if (k == 4) {
                xattn_fwd_8warp(
                    S.stage_x, S.cur.mu_slots, S.wq, S.wk, S.wv, gamma_attn_h,
                    S.ws.xattn_scr, tid
                );
            }
            monoid_stage_fwd_one_8warp(
                k, S.stage_x, S.ws.p.scr_ry, S.ws.p.scr_rv, S.ws.p.scr_tyv, S.ws.p.scr_uk,
                S.mu_cur, erase_logit + bt_idx * 8, p_anc + bt_idx * 256,
                c_cb + bt_idx * 8, p_cb + bt_idx * 256,
                phi + bt_idx * 64, psi + bt_idx * 64, beta_t,
                S.torus, &S.Z[0][0][0], S.rw, 33, tid
            );
        }

        if (tid < 32) {
            float vh = S.stage_x[0][tid];
            S.cur.v_prev[tid] = vh;
            v_hat_seq[bt_idx * 32 + tid] = vh;
        }
        S.cur.jac_prev[tid >> 3][tid & 7] = S.stage_x[1 + (tid & 7)][tid >> 3];
        if (tid < 8) S.cur.d_prev[tid] = S.r_t[tid];
        if (tid == 0) { S.cur.started = 1; last_valid_t = t; }
        __syncthreads();
    }

    if (tid < 32) v_prev_T[bh * 32 + tid] = S.cur.v_prev[tid];
    jac_prev_T[bh * 256 + tid] = S.cur.jac_prev[tid >> 3][tid & 7];
    v_slots_T[bh * 256 + tid] = S.cur.v_slots[warp][lane];
    if (tid < 64) {
        int r = tid >> 3, c = tid & 7;
        lam_last_T[bh * 64 + tid] = S.cur.lam_last[sym_idx(r, c)];
        mu_slots_T[bh * 64 + tid] = S.cur.mu_slots[r][c];
    }
    for (int idx = tid; idx < 512; idx += 256) {
        int d = idx >> 6, rem_v = idx & 63, r = rem_v >> 3, c = rem_v & 7;
        lam_slots_T[bh * 512 + idx] = S.cur.lam_slots[d][sym_idx(r, c)];
    }
    if (tid < 8) d_prev_T[bh * 8 + tid] = S.cur.d_prev[tid];
    if (tid == 0) {
        started_T[bh] = (S.cur.started != 0) ? 1 : 0;
        last_valid_t_out[bh] = last_valid_t;
    }
}

struct alignas(16) StepTapeLightV126 {
    float v_prev_in[32];      // 128 B
    float jac_prev_in[32][8]; // 1024 B
    float d_prev_in[8];       // 32 B
    float delta[8];           // 32 B
    float lam_upd[36];        // 144 B
    int started_in;           // 4 B
    int cont;                 // 4 B
    int valid;                // 4 B
    int pad;                  // 4 B -> 1376 B
};

struct alignas(16) BwdFixedV126 {
    union {
        struct {
            StateCkptV126 rep;     // 3776 B
            float stage_x[9][32];  // 1152 B
            union {
                struct {
                    float scr_ry[9][32];
                    float scr_rv[32];
                    float scr_tyv[32];
                    float scr_uk[32];
                } p;
                float xattn_pad[856]; // 3424 B
            } ws;
        } r; // 8352 B
        struct {
            float stage_x0[32];                // 128 B
            float stage_x_4_to_7[4][9][32];    // 4608 B
            float stage_x_mid[9][32];          // 1152 B
            float d_x[9][32];                  // 1152 B
            float scr_x[9][32];                // 1152 B -> 8192 B
        } m;
    } u; // 8352 B
    float d_mu_slots[8][8];      // 256 B
    float d_lam_slots[8][36];    // 1152 B
    float d_v_slots[8][32];      // 1024 B
    float d_v_prev[32];          // 128 B
    float d_jac_prev[32][8];     // 1024 B
    float d_d_prev[8];           // 32 B
    float d_r_t[8];              // 32 B
    float lam_A[8][8];           // 256 B
    float lam_B[8][8];           // 256 B
    float lam_C[8][8];           // 256 B
    float lam_D[8][8];           // 256 B
    float lam_L[8][8];           // 256 B
    float lam_P[8][8];           // 256 B
    float mu_post[8][8];         // 256 B
    float mu_cur[8];             // 32 B
    float d_mu_cur[8];           // 32 B
    float r_t[8];                // 32 B
    float q_t[8];                // 32 B
    float r_kv_t[8];             // 32 B
    float g_kv_tmp[8];           // 32 B
    float vec_a[8];              // 32 B
    float vec_b[8];              // 32 B
    float vec_c[8];              // 32 B
    float d_theta_q_loc[8];      // 32 B
    float d_gamma_attn_loc;      // 4 B
    float d_beta_tmp;            // 4 B
    float pad_f[2];              // 8 B -> 14128 B
};

__device__ __forceinline__ void monoid_bwd_phase3_v126(
    int bt_idx,
    const float m_vec[8],
    const float mu_slots_xattn[8][8],
    const float* __restrict__ v0_seq,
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
    BwdFixedV126& F,
    float* __restrict__ d_v0_seq,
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
    float& d_beta_acc,
    int lane
) {
    const float* el_p = erase_logit + bt_idx * 8;
    const float* pa_p = p_anc + bt_idx * 256;
    const float* ccb_p = c_cb + bt_idx * 8;
    const float* pcb_p = p_cb + bt_idx * 256;
    const float* phi_p = phi + bt_idx * 64;
    const float* psi_p = psi + bt_idx * 64;
    float bt = beta[bt_idx];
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
            for (int c = 0; c < 9; ++c) F.u.m.stage_x_mid[c][lane] = F.u.m.scr_x[c][lane];
            __syncwarp(0xffffffffu);
            warp_xattn_fwd_warp0(F.u.m.stage_x_mid, mu_slots_xattn, w_q_h, w_k_h, w_v_h, gamma_attn_h, x_scr, lane);
            for (int c = 0; c < 9; ++c) F.u.m.scr_x[c][lane] = F.u.m.stage_x_mid[c][lane];
            __syncwarp(0xffffffffu);
        } else if (k >= 5) {
            for (int c = 0; c < 9; ++c) F.u.m.stage_x_4_to_7[k - 4][c][lane] = F.u.m.scr_x[c][lane];
            __syncwarp(0xffffffffu);
        }
        monoid_stage_fwd_one_warp0(
            k, F.u.m.scr_x, m_vec, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
            torus_h, root_z_h, root_w_h, lane
        );
    }

    float* del_p = d_erase_logit + bt_idx * 8;
    float* dpa_p = d_p_anc + bt_idx * 256;
    float* dccb_p = d_c_cb + bt_idx * 8;
    float* dpcb_p = d_p_cb + bt_idx * 256;
    float* dphi_p = d_phi + bt_idx * 64;
    float* dpsi_p = d_psi + bt_idx * 64;

    for (int k = 7; k >= 4; --k) {
        const float (*xin)[32] = (k == 4) ? F.u.m.stage_x_mid : F.u.m.stage_x_4_to_7[k - 4];
        monoid_stage_bwd_one_j2(
            k, xin, F.u.m.d_x, F.u.m.scr_x, m_vec,
            el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
            torus_h, root_z_h, root_w_h,
            d_m_out, del_p, dpa_p, dccb_p, dpcb_p, dphi_p, dpsi_p, d_beta_acc,
            d_torus_bh, d_B_schur_bh, lane
        );
        if (k == 4) {
            warp_xattn_bwd(
                F.u.m.stage_x_4_to_7[0], F.u.m.d_x, mu_slots_xattn,
                w_q_h, w_k_h, w_v_h, gamma_attn_h,
                F.d_mu_slots, d_wq_bh, d_wk_bh, d_wv_bh, F.d_gamma_attn_loc, x_scr, lane
            );
        }
    }

    F.u.m.scr_x[0][lane] = F.u.m.stage_x0[lane];
    for (int c = 1; c <= 8; ++c) F.u.m.scr_x[c][lane] = 0.0f;
    __syncwarp(0xffffffffu);
    for (int k = 0; k < 3; ++k) {
        monoid_stage_fwd_one_warp0(
            k, F.u.m.scr_x, m_vec, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
            torus_h, root_z_h, root_w_h, lane
        );
        for (int c = 0; c < 9; ++c) F.u.m.stage_x_4_to_7[1 + k][c][lane] = F.u.m.scr_x[c][lane];
        __syncwarp(0xffffffffu);
    }

    F.u.m.stage_x_4_to_7[0][0][lane] = F.u.m.stage_x0[lane];
    for (int c = 1; c <= 8; ++c) F.u.m.stage_x_4_to_7[0][c][lane] = 0.0f;
    __syncwarp(0xffffffffu);

    for (int k = 3; k >= 0; --k) {
        const float (*xin)[32] = F.u.m.stage_x_4_to_7[k];
        monoid_stage_bwd_one_j2(
            k, xin, F.u.m.d_x, F.u.m.scr_x, m_vec,
            el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, bt,
            torus_h, root_z_h, root_w_h,
            d_m_out, del_p, dpa_p, dccb_p, dpcb_p, dphi_p, dpsi_p, d_beta_acc,
            d_torus_bh, d_B_schur_bh, lane
        );
    }
    d_v0_seq[bt_idx * 32 + lane] += F.u.m.d_x[0][lane];
    if (lane == 0) d_beta[bt_idx] += d_beta_acc;
}

extern "C" __global__ void cabinet_v126_bwd_kernel(
    int B, int H_cab, int T, int ckpt_stride, int num_chunks, int has_init_state,
    float gamma_prior, float lambda_eq, float damping,
    const float* __restrict__ v_seq,
    const float* __restrict__ v0_seq,
    const float* __restrict__ v_cand,
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    const float* __restrict__ beta,
    const float* __restrict__ route_lie,
    const float* __restrict__ r_kv,
    const float* __restrict__ q_read,
    const unsigned char* __restrict__ valid_blk,
    const float* __restrict__ torus_theta,
    const float* __restrict__ root_z,
    const float* __restrict__ root_w,
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    const float* __restrict__ gamma_attn_arr,
    const float* __restrict__ theta_q,
    const StateCkptV126* __restrict__ ckpt_buf,
    const int* __restrict__ last_valid_t_global_arr,
    const float* __restrict__ d_v_hat_seq,
    const float* __restrict__ d_v_read_seq,
    const float* __restrict__ d_mu_read_seq,
    const float* __restrict__ d_lam_diag_read_seq,
    const float* __restrict__ d_v_prev_T,
    const float* __restrict__ d_jac_prev_T,
    const float* __restrict__ d_lam_last_T,
    const float* __restrict__ d_mu_slots_T,
    const float* __restrict__ d_lam_slots_T,
    const float* __restrict__ d_v_slots_T,
    const float* __restrict__ d_d_prev_T,
    float* __restrict__ d_v_seq,
    float* __restrict__ d_v0_seq,
    float* __restrict__ d_v_cand,
    float* __restrict__ d_erase_logit,
    float* __restrict__ d_p_anc,
    float* __restrict__ d_c_cb,
    float* __restrict__ d_p_cb,
    float* __restrict__ d_phi,
    float* __restrict__ d_psi,
    float* __restrict__ d_beta,
    float* __restrict__ d_route_lie,
    float* __restrict__ d_r_kv,
    float* __restrict__ d_q_read,
    float* __restrict__ d_torus_per_bh,
    float* __restrict__ d_B_schur_per_bh,
    float* __restrict__ d_wq_per_bh,
    float* __restrict__ d_wk_per_bh,
    float* __restrict__ d_wv_per_bh,
    float* __restrict__ d_gamma_per_bh,
    float* __restrict__ d_theta_q_per_bh,
    float* __restrict__ d_v_prev_0,
    float* __restrict__ d_jac_prev_0,
    float* __restrict__ d_lam_last_0,
    float* __restrict__ d_mu_slots_0,
    float* __restrict__ d_lam_slots_0,
    float* __restrict__ d_v_slots_0,
    float* __restrict__ d_d_prev_0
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

    float* d_torus_bh = d_torus_per_bh + bh * 64;
    float* d_B_schur_bh = d_B_schur_per_bh + bh * 4096;
    float* d_wq_bh = d_wq_per_bh + bh * 512;
    float* d_wk_bh = d_wk_per_bh + bh * 128;
    float* d_wv_bh = d_wv_per_bh + bh * 256;

    extern __shared__ unsigned char smem_raw[];
    BwdFixedV126& F = *reinterpret_cast<BwdFixedV126*>(smem_raw);
    int n_sub = (ckpt_stride + 3) / 4;
    int n_sub_rem = (n_sub > 1) ? (n_sub - 1) : 0;
    size_t off = sizeof(BwdFixedV126);

    size_t sub_stride_b = 3632; // mu[64] + lam[288] + v_slots[256] + v_prev[32] + jac[256] + d_prev[8] + int[4]
    unsigned char* sub_ckpt_raw = smem_raw + off;
    off += (size_t)n_sub_rem * sub_stride_b;

    size_t snap_stride_b = 2432; // mu[64] + lam[288] + v_slots[256]
    unsigned char* local_snaps_raw = smem_raw + off;
    off += (size_t)4 * snap_stride_b;

    StepTapeLightV126* local_tape = reinterpret_cast<StepTapeLightV126*>(smem_raw + off);

    for (int idx = tid; idx < 4 * 1024; idx += 256) d_B_schur_bh[idx] = 0.0f;
    for (int idx = tid; idx < 16 * 32; idx += 256) d_wq_bh[idx] = 0.0f;
    if (tid < 128) d_wk_bh[tid] = 0.0f;
    d_wv_bh[tid] = 0.0f;
    if (tid < 64) d_torus_bh[tid] = 0.0f;
    if (tid < 8) F.d_theta_q_loc[tid] = 0.0f;
    if (tid == 0) F.d_gamma_attn_loc = 0.0f;

    for (int idx = tid; idx < T * 32; idx += 256) {
        d_v_seq[bh * T * 32 + idx] = 0.0f;
        d_v0_seq[bh * T * 32 + idx] = 0.0f;
        d_v_cand[bh * T * 32 + idx] = 0.0f;
    }
    for (int idx = tid; idx < T * 8; idx += 256) {
        d_erase_logit[bh * T * 8 + idx] = 0.0f;
        d_route_lie[bh * T * 8 + idx] = 0.0f;
        d_r_kv[bh * T * 8 + idx] = 0.0f;
        d_q_read[bh * T * 8 + idx] = 0.0f;
        d_c_cb[bh * T * 8 + idx] = 0.0f;
    }
    for (int idx = tid; idx < T * 256; idx += 256) {
        d_p_anc[bh * T * 256 + idx] = 0.0f;
        d_p_cb[bh * T * 256 + idx] = 0.0f;
    }
    for (int idx = tid; idx < T * 64; idx += 256) {
        d_phi[bh * T * 64 + idx] = 0.0f;
        d_psi[bh * T * 64 + idx] = 0.0f;
    }
    for (int idx = tid; idx < T; idx += 256) d_beta[bh * T + idx] = 0.0f;

    if (tid < 64) F.d_mu_slots[tid >> 3][tid & 7] = d_mu_slots_T[bh * 64 + tid];
    for (int idx = tid; idx < 8 * 36; idx += 256) {
        int d = idx / 36, s = idx % 36, r, c;
        sym_rc(s, r, c);
        int base = bh * 512 + d * 64;
        float g_rc = d_lam_slots_T[base + r * 8 + c];
        float g_cr = d_lam_slots_T[base + c * 8 + r];
        F.d_lam_slots[d][s] = (r == c) ? g_rc : (g_rc + g_cr);
    }
    F.d_v_slots[warp][lane] = d_v_slots_T[bh * 256 + tid];
    if (tid < 32) F.d_v_prev[tid] = d_v_prev_T[bh * 32 + tid];
    F.d_jac_prev[tid >> 3][tid & 7] = d_jac_prev_T[bh * 256 + tid];
    if (tid < 8) F.d_d_prev[tid] = d_d_prev_T[bh * 8 + tid];

    int last_valid_t_global = last_valid_t_global_arr[bh];
    __syncthreads();

    for (int ch = num_chunks - 1; ch >= 0; --ch) {
        int t_start = ch * ckpt_stride;
        int n_steps = T - t_start;
        if (n_steps > ckpt_stride) n_steps = ckpt_stride;

        // 1. Forward replay across chunk `ch` to populate sub_ckpt[1..n_sub-1]
        load_ckpt_v126(&ckpt_buf[bh * num_chunks + ch], F.u.r.rep, tid);
        __syncthreads();

        for (int s = 0; s < n_steps; ++s) {
            int t = t_start + s;
            int bt_idx = bh * T + t;
            if ((s & 3) == 0 && s > 0) {
                int sb_m1 = (s >> 2) - 1;
                unsigned char* dst_p = sub_ckpt_raw + (size_t)sb_m1 * sub_stride_b;
                float* d_mu = reinterpret_cast<float*>(dst_p);
                float* d_lam = d_mu + 64;
                float* d_vs = d_lam + 8 * 36;
                float* d_rest = d_vs + 256;
                if (tid < 64) d_mu[tid] = F.u.r.rep.mu_slots[tid >> 3][tid & 7];
                for (int idx = tid; idx < 8 * 36; idx += 256) d_lam[idx] = F.u.r.rep.lam_slots[idx / 36][idx % 36];
                d_vs[tid] = F.u.r.rep.v_slots[warp][lane];
                if (tid < 32) d_rest[tid] = F.u.r.rep.v_prev[tid];
                d_rest[32 + tid] = F.u.r.rep.jac_prev[tid >> 3][tid & 7];
                if (tid < 8) d_rest[288 + tid] = F.u.r.rep.d_prev[tid];
                if (tid == 0) {
                    int* di = reinterpret_cast<int*>(d_rest + 296);
                    di[0] = F.u.r.rep.started;
                }
            }
            __syncthreads();

            int val = (valid_blk[b * T + t] != 0) ? 1 : 0;
            if (!val) continue;

            float beta_t = beta[bt_idx];
            if (F.u.r.rep.started) {
                eval_phase1_v126(
                    bt_idx, beta_t, lambda_eq, damping,
                    v_seq, theta_q_h, F.u.r.rep.lam_slots, F.u.r.rep.v_prev, F.u.r.rep.jac_prev, F.u.r.rep.d_prev,
                    F.lam_A, F.lam_B, F.lam_C, F.lam_L, F.lam_P, F.lam_D, F.vec_c, F.vec_b, tid
                );
                if (tid < 64) {
                    int d = tid >> 3, k = tid & 7;
                    F.u.r.rep.mu_slots[d][k] += F.u.r.rep.d_prev[d] * F.vec_c[k];
                }
                for (int idx = tid; idx < 8 * 36; idx += 256) {
                    int d = idx / 36, k = idx % 36, r, c;
                    sym_rc(k, r, c);
                    F.u.r.rep.lam_slots[d][k] += F.u.r.rep.d_prev[d] * (F.lam_C[r][c] - F.lam_A[r][c]);
                }
                __syncthreads();
            }

            if (tid < 8) {
                F.r_t[tid] = route_lie[bt_idx * 8 + tid];
                F.r_kv_t[tid] = r_kv[bt_idx * 8 + tid];
            }
            __syncthreads();

            if (tid < 8) {
                float mc = 0.0f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) mc = fmaf(F.r_t[d], F.u.r.rep.mu_slots[d][tid], mc);
                F.mu_cur[tid] = mc;
            }
            {
                float g_kv_s = beta_t * F.r_kv_t[warp];
                F.u.r.rep.v_slots[warp][lane] = (1.0f - g_kv_s) * F.u.r.rep.v_slots[warp][lane] + g_kv_s * v_cand[bt_idx * 32 + lane];
            }
            if (tid < 32) {
                F.u.r.stage_x[0][tid] = v0_seq[bt_idx * 32 + tid];
            } else {
                F.u.r.stage_x[1 + (warp - 1)][lane] = 0.0f;
            }
            if (warp == 0) F.u.r.stage_x[8][lane] = 0.0f;
            __syncthreads();

            for (int k = 0; k < 8; ++k) {
                if (k == 4) {
                    xattn_fwd_8warp(
                        F.u.r.stage_x, F.u.r.rep.mu_slots, w_q_h, w_k_h, w_v_h, gamma_attn_h,
                        F.u.r.ws.xattn_pad, tid
                    );
                }
                monoid_stage_fwd_one_8warp(
                    k, F.u.r.stage_x, F.u.r.ws.p.scr_ry, F.u.r.ws.p.scr_rv, F.u.r.ws.p.scr_tyv, F.u.r.ws.p.scr_uk,
                    F.mu_cur, erase_logit + bt_idx * 8, p_anc + bt_idx * 256,
                    c_cb + bt_idx * 8, p_cb + bt_idx * 256,
                    phi + bt_idx * 64, psi + bt_idx * 64, beta_t,
                    torus_h, root_z_h, root_w_h, 32, tid
                );
            }

            if (tid < 32) F.u.r.rep.v_prev[tid] = F.u.r.stage_x[0][tid];
            F.u.r.rep.jac_prev[tid >> 3][tid & 7] = F.u.r.stage_x[1 + (tid & 7)][tid >> 3];
            if (tid < 8) F.u.r.rep.d_prev[tid] = F.r_t[tid];
            if (tid == 0) F.u.r.rep.started = 1;
            __syncthreads();
        }

        // 2. Reverse pass across 4-step sub-blocks
        int max_sb = (n_steps - 1) >> 2;
        for (int sb = max_sb; sb >= 0; --sb) {
            int s0 = sb * 4;
            int s1 = s0 + 4;
            if (s1 > n_steps) s1 = n_steps;

            if (sb == 0) {
                load_ckpt_v126(&ckpt_buf[bh * num_chunks + ch], F.u.r.rep, tid);
            } else {
                const unsigned char* src_p = sub_ckpt_raw + (size_t)(sb - 1) * sub_stride_b;
                const float* s_mu = reinterpret_cast<const float*>(src_p);
                const float* s_lam = s_mu + 64;
                const float* s_vs = s_lam + 8 * 36;
                const float* s_rest = s_vs + 256;
                if (tid < 64) F.u.r.rep.mu_slots[tid >> 3][tid & 7] = s_mu[tid];
                for (int idx = tid; idx < 8 * 36; idx += 256) F.u.r.rep.lam_slots[idx / 36][idx % 36] = s_lam[idx];
                F.u.r.rep.v_slots[warp][lane] = s_vs[tid];
                if (tid < 32) F.u.r.rep.v_prev[tid] = s_rest[tid];
                F.u.r.rep.jac_prev[tid >> 3][tid & 7] = s_rest[32 + tid];
                if (tid < 8) F.u.r.rep.d_prev[tid] = s_rest[288 + tid];
                if (tid == 0) {
                    const int* si = reinterpret_cast<const int*>(s_rest + 296);
                    F.u.r.rep.started = si[0];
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
                float* snap_vs = snap_lam + 8 * 36;
                if (tid < 64) snap_mu[tid] = F.u.r.rep.mu_slots[tid >> 3][tid & 7];
                for (int idx = tid; idx < 8 * 36; idx += 256) snap_lam[idx] = F.u.r.rep.lam_slots[idx / 36][idx % 36];
                snap_vs[tid] = F.u.r.rep.v_slots[warp][lane];

                if (tid < 32) local_tape[ls].v_prev_in[tid] = F.u.r.rep.v_prev[tid];
                local_tape[ls].jac_prev_in[tid >> 3][tid & 7] = F.u.r.rep.jac_prev[tid >> 3][tid & 7];
                if (tid < 8) local_tape[ls].d_prev_in[tid] = F.u.r.rep.d_prev[tid];
                int val = (valid_blk[b * T + t] != 0) ? 1 : 0;
                int cont = (val && F.u.r.rep.started) ? 1 : 0;
                if (tid == 0) {
                    local_tape[ls].started_in = F.u.r.rep.started;
                    local_tape[ls].cont = cont;
                    local_tape[ls].valid = val;
                }
                __syncthreads();
                if (!val) continue;

                float beta_t = beta[bt_idx];
                if (cont) {
                    eval_phase1_v126(
                        bt_idx, beta_t, lambda_eq, damping,
                        v_seq, theta_q_h, F.u.r.rep.lam_slots, F.u.r.rep.v_prev, F.u.r.rep.jac_prev, F.u.r.rep.d_prev,
                        F.lam_A, F.lam_B, F.lam_C, F.lam_L, F.lam_P, F.lam_D, F.vec_c, F.vec_b, tid
                    );
                    if (tid < 8) local_tape[ls].delta[tid] = F.vec_c[tid];
                    if (tid < 36) {
                        int r, c; sym_rc(tid, r, c);
                        local_tape[ls].lam_upd[tid] = F.lam_C[r][c];
                    }
                    if (ss < s1 - 1) {
                        if (tid < 64) {
                            int d = tid >> 3, k = tid & 7;
                            F.u.r.rep.mu_slots[d][k] += F.u.r.rep.d_prev[d] * F.vec_c[k];
                        }
                        for (int idx = tid; idx < 8 * 36; idx += 256) {
                            int d = idx / 36, k = idx % 36, r, c;
                            sym_rc(k, r, c);
                            F.u.r.rep.lam_slots[d][k] += F.u.r.rep.d_prev[d] * (F.lam_C[r][c] - F.lam_A[r][c]);
                        }
                    }
                    __syncthreads();
                }

                if (ss < s1 - 1) {
                    if (tid < 8) {
                        F.r_t[tid] = route_lie[bt_idx * 8 + tid];
                        F.r_kv_t[tid] = r_kv[bt_idx * 8 + tid];
                    }
                    __syncthreads();
                    if (tid < 8) {
                        float mc = 0.0f;
                        #pragma unroll
                        for (int d = 0; d < 8; ++d) mc = fmaf(F.r_t[d], F.u.r.rep.mu_slots[d][tid], mc);
                        F.mu_cur[tid] = mc;
                    }
                    {
                        float g_kv_s = beta_t * F.r_kv_t[warp];
                        F.u.r.rep.v_slots[warp][lane] = (1.0f - g_kv_s) * F.u.r.rep.v_slots[warp][lane] + g_kv_s * v_cand[bt_idx * 32 + lane];
                    }
                    if (tid < 32) {
                        F.u.r.stage_x[0][tid] = v0_seq[bt_idx * 32 + tid];
                    } else {
                        F.u.r.stage_x[1 + (warp - 1)][lane] = 0.0f;
                    }
                    if (warp == 0) F.u.r.stage_x[8][lane] = 0.0f;
                    __syncthreads();

                    for (int k = 0; k < 8; ++k) {
                        if (k == 4) {
                            xattn_fwd_8warp(
                                F.u.r.stage_x, F.u.r.rep.mu_slots, w_q_h, w_k_h, w_v_h, gamma_attn_h,
                                F.u.r.ws.xattn_pad, tid
                            );
                        }
                        monoid_stage_fwd_one_8warp(
                            k, F.u.r.stage_x, F.u.r.ws.p.scr_ry, F.u.r.ws.p.scr_rv, F.u.r.ws.p.scr_tyv, F.u.r.ws.p.scr_uk,
                            F.mu_cur, erase_logit + bt_idx * 8, p_anc + bt_idx * 256,
                            c_cb + bt_idx * 8, p_cb + bt_idx * 256,
                            phi + bt_idx * 64, psi + bt_idx * 64, beta_t,
                            torus_h, root_z_h, root_w_h, 32, tid
                        );
                    }
                    if (tid < 32) F.u.r.rep.v_prev[tid] = F.u.r.stage_x[0][tid];
                    F.u.r.rep.jac_prev[tid >> 3][tid & 7] = F.u.r.stage_x[1 + (tid & 7)][tid >> 3];
                    if (tid < 8) F.u.r.rep.d_prev[tid] = F.r_t[tid];
                    if (tid == 0) F.u.r.rep.started = 1;
                    __syncthreads();
                }
            }

            // Reverse loop over s = s1 - 1 down to s0
            for (int s = s1 - 1; s >= s0; --s) {
                int ls = s - s0;
                int t = t_start + s;
                int bt_idx = bh * T + t;
                if (!local_tape[ls].valid) {
                    if (tid < 32) {
                        d_v_seq[bt_idx * 32 + tid] += d_v_hat_seq[bt_idx * 32 + tid];
                        d_v_cand[bt_idx * 32 + tid] += d_v_read_seq[bt_idx * 32 + tid];
                    }
                    __syncthreads();
                    continue;
                }

                const float* snap_mu = reinterpret_cast<const float*>(local_snaps_raw + (size_t)ls * snap_stride_b);
                const float* snap_lam = snap_mu + 64;
                const float* snap_vs = snap_lam + 8 * 36;
                float beta_t = beta[bt_idx];

                if (tid < 64) {
                    int d = tid >> 3, k = tid & 7;
                    float add = local_tape[ls].cont ? (local_tape[ls].d_prev_in[d] * local_tape[ls].delta[k]) : 0.0f;
                    F.mu_post[d][k] = snap_mu[tid] + add;
                }
                if (tid < 8) {
                    F.r_t[tid] = route_lie[bt_idx * 8 + tid];
                    F.q_t[tid] = q_read[bt_idx * 8 + tid];
                    F.r_kv_t[tid] = r_kv[bt_idx * 8 + tid];
                    F.d_r_t[tid] = F.d_d_prev[tid];
                    F.d_d_prev[tid] = 0.0f;
                }
                __syncthreads();

                if (tid < 8) {
                    float mc = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) mc = fmaf(F.r_t[d], F.mu_post[d][tid], mc);
                    F.mu_cur[tid] = mc;
                    F.d_mu_cur[tid] = 0.0f;
                }

                // Readouts + Substate B unroll (before Phase 1 unroll!)
                {
                    float g_kv_s = beta_t * F.r_kv_t[warp];
                    float v_old = snap_vs[tid];
                    float vc = v_cand[bt_idx * 32 + lane];
                    float v_new = (1.0f - g_kv_s) * v_old + g_kv_s * vc;
                    float dvr = d_v_read_seq[bt_idx * 32 + lane];
                    float dq_v = warp_sum32(dvr * v_new);

                    float dq_ml = 0.0f;
                    if (lane < 8) {
                        int k = lane;
                        int si = sym_idx(k, k);
                        float lp = snap_lam[warp * 36 + si];
                        if (local_tape[ls].cont) {
                            float lpr = 0.0f;
                            #pragma unroll
                            for (int d2 = 0; d2 < 8; ++d2) lpr = fmaf(local_tape[ls].d_prev_in[d2], snap_lam[d2 * 36 + si], lpr);
                            lp += local_tape[ls].d_prev_in[warp] * (local_tape[ls].lam_upd[si] - lpr);
                        }
                        float dmr = d_mu_read_seq[bt_idx * 8 + k];
                        float dlr = d_lam_diag_read_seq[bt_idx * 8 + k];
                        float qs = F.q_t[warp];
                        F.d_mu_slots[warp][k] += qs * dmr;
                        F.d_lam_slots[warp][si] += qs * dlr;
                        dq_ml = dmr * F.mu_post[warp][k] + dlr * lp;
                    }
                    float dq_ml_sum = warp_sum32(dq_ml);
                    if (lane == 0) d_q_read[bt_idx * 8 + warp] = dq_v + dq_ml_sum;

                    float dvs_new = F.d_v_slots[warp][lane] + F.q_t[warp] * dvr;
                    float dg_kv_s = warp_sum32(dvs_new * (vc - v_old));
                    if (lane == 0) {
                        d_r_kv[bt_idx * 8 + warp] = beta_t * dg_kv_s;
                        F.g_kv_tmp[warp] = F.r_kv_t[warp] * dg_kv_s;
                    }
                    F.u.m.scr_x[warp][lane] = g_kv_s * dvs_new;
                    F.d_v_slots[warp][lane] = (1.0f - g_kv_s) * dvs_new;
                }
                __syncthreads();

                if (tid < 32) {
                    float dvc = 0.0f;
                    #pragma unroll
                    for (int s_i = 0; s_i < 8; ++s_i) dvc += F.u.m.scr_x[s_i][tid];
                    d_v_cand[bt_idx * 32 + tid] += dvc;
                }
                if (tid == 0) {
                    float db_kv = 0.0f;
                    #pragma unroll
                    for (int s_i = 0; s_i < 8; ++s_i) db_kv += F.g_kv_tmp[s_i];
                    d_beta[bt_idx] += db_kv;
                }
                __syncthreads();

                // If t == last_valid_t_global, route d_lam_last_T -> lam_slots_post
                if (t == last_valid_t_global) {
                    if (tid < 64) {
                        int r = tid >> 3, c = tid & 7;
                        F.lam_A[r][c] = 0.5f * (d_lam_last_T[bh * 64 + r * 8 + c] + d_lam_last_T[bh * 64 + c * 8 + r]);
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
                                    for (int d2 = 0; d2 < 8; ++d2) lpr = fmaf(local_tape[ls].d_prev_in[d2], snap_lam[d2 * 36 + si], lpr);
                                    lp += local_tape[ls].d_prev_in[d] * (local_tape[ls].lam_upd[si] - lpr);
                                }
                                dot = fmaf(F.lam_A[r][c], lp, dot);
                            }
                        }
                        F.d_r_t[d] += dot;
                    }
                    for (int idx = tid; idx < 8 * 36; idx += 256) {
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
                {
                    int d = tid >> 3, c = tid & 7;
                    F.u.m.d_x[1 + c][d] = F.d_jac_prev[d][c];
                    F.d_jac_prev[d][c] = 0.0f;
                }
                if (tid == 0) F.d_beta_tmp = 0.0f;
                __syncthreads();

                // Phase 3: Monoid + XAttn backward (Warp 0)
                if (warp == 0) {
                    monoid_bwd_phase3_v126(
                        bt_idx, F.mu_cur, F.mu_post,
                        v0_seq, erase_logit, p_anc, c_cb, p_cb, phi, psi, beta,
                        torus_h, root_z_h, root_w_h, w_q_h, w_k_h, w_v_h, gamma_attn_h,
                        F, d_v0_seq, d_erase_logit, d_p_anc, d_c_cb, d_p_cb, d_phi, d_psi, d_beta,
                        d_torus_bh, d_B_schur_bh, d_wq_bh, d_wk_bh, d_wv_bh,
                        F.d_mu_cur, F.d_beta_tmp, lane
                    );
                }
                __syncthreads();

                // Phase 2 backward: mu_cur = sum_d r_t[d] * mu_post[d]
                if (tid < 8) {
                    int d = tid;
                    float dot = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) dot = fmaf(F.d_mu_cur[k], F.mu_post[d][k], dot);
                    d_route_lie[bt_idx * 8 + d] = F.d_r_t[d] + dot;
                }
                if (tid < 64) {
                    int d = tid >> 3, k = tid & 7;
                    F.d_mu_slots[d][k] += F.r_t[d] * F.d_mu_cur[k];
                }
                __syncthreads();

                if (!local_tape[ls].cont) continue;

                if (tid == 0) F.d_beta_tmp = 0.0f;

                // 1a. Unroll slots update
                if (tid < 8) {
                    float dd = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) dd = fmaf(local_tape[ls].d_prev_in[d], F.d_mu_slots[d][tid], dd);
                    F.vec_a[tid] = dd;
                }
                if (tid < 64) {
                    int r = tid >> 3, c = tid & 7;
                    int si = sym_idx(r, c);
                    float mult = (r == c) ? 1.0f : 0.5f;
                    float dl = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) dl = fmaf(local_tape[ls].d_prev_in[d], mult * F.d_lam_slots[d][si], dl);
                    F.lam_A[r][c] = dl;
                }
                __syncthreads();
                if (tid < 64) {
                    int r = tid >> 3, c = tid & 7;
                    float sym = 0.5f * (F.lam_A[r][c] + F.lam_A[c][r]);
                    F.lam_B[r][c] = sym;
                    F.lam_C[r][c] = -sym;
                }
                if (tid < 8) {
                    int d = tid;
                    float add_d = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) add_d = fmaf(F.d_mu_slots[d][k], local_tape[ls].delta[k], add_d);
                    for (int si = 0; si < 36; ++si) {
                        float lpr = 0.0f;
                        #pragma unroll
                        for (int d2 = 0; d2 < 8; ++d2) lpr = fmaf(local_tape[ls].d_prev_in[d2], snap_lam[d2 * 36 + si], lpr);
                        add_d = fmaf(F.d_lam_slots[d][si], local_tape[ls].lam_upd[si] - lpr, add_d);
                    }
                    F.d_d_prev[d] += add_d;
                }
                __syncthreads();
                for (int idx = tid; idx < 8 * 36; idx += 256) {
                    int d = idx / 36, si = idx % 36, r, c;
                    sym_rc(si, r, c);
                    float mult = (r == c) ? 1.0f : 2.0f;
                    F.d_lam_slots[d][si] += local_tape[ls].d_prev_in[d] * mult * F.lam_C[r][c];
                }
                __syncthreads();

                // Recompute lam_p_raw -> F.lam_A
                if (tid < 36) {
                    int r, c; sym_rc(tid, r, c);
                    float lpr = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) lpr = fmaf(local_tape[ls].d_prev_in[d], snap_lam[d * 36 + tid], lpr);
                    F.lam_A[r][c] = lpr;
                    F.lam_A[c][r] = lpr;
                }
                if (tid < 64) {
                    int r = tid >> 3, c = tid & 7;
                    float lu = local_tape[ls].lam_upd[sym_idx(r, c)];
                    F.lam_P[r][c] = lu + ((r == c) ? damping : 0.0f);
                }
                __syncthreads();

                if (warp == 0) {
                    warp_chol8(F.lam_P, F.lam_L, lane);
                    warp_chol8_solve_vec(F.lam_L, F.vec_a, F.vec_b, lane);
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
                {
                    int d = tid >> 3, k = tid & 7;
                    float err_d = v_seq[bt_idx * 32 + d] - local_tape[ls].v_prev_in[d];
                    float dj = beta_t * err_d * F.vec_b[k];
                    float acc = 0.0f;
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) acc = fmaf(local_tape[ls].jac_prev_in[d][l], F.lam_D[l][k], acc);
                    F.d_jac_prev[d][k] += dj + 2.0f * beta_t * acc;
                }
                __syncthreads();

                // 1c. Backprop d_lam_p (F.lam_D) through beta-gated congruent decay
                if (warp == 0) {
                    warp_congruent_beta_bwd(
                        F.lam_A, F.lam_D, theta_q_h, beta_t, lambda_eq,
                        F.lam_B, F.d_theta_q_loc, F.d_beta_tmp, lane
                    );
                }
                __syncthreads();
                if (tid == 0) d_beta[bt_idx] += F.d_beta_tmp;

                // 1d. Accumulate d_lam_p_raw (F.lam_B) into F.d_lam_slots and F.d_d_prev
                for (int idx = tid; idx < 8 * 36; idx += 256) {
                    int d = idx / 36, si = idx % 36, r, c;
                    sym_rc(si, r, c);
                    float mult = (r == c) ? 1.0f : 2.0f;
                    F.d_lam_slots[d][si] += local_tape[ls].d_prev_in[d] * mult * F.lam_B[r][c];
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
                    F.d_d_prev[d] += dot;
                }
                __syncthreads();
            }
        }
    }

    if (has_init_state) {
        if (tid < 32) d_v_prev_0[bh * 32 + tid] = F.d_v_prev[tid];
        d_jac_prev_0[bh * 256 + tid] = F.d_jac_prev[tid >> 3][tid & 7];
        if (tid < 64) {
            int r = tid >> 3, c = tid & 7;
            float dl0 = 0.5f * (d_lam_last_T[bh * 64 + r * 8 + c] + d_lam_last_T[bh * 64 + c * 8 + r]);
            d_lam_last_0[bh * 64 + tid] = (last_valid_t_global < 0) ? dl0 : 0.0f;
            d_mu_slots_0[bh * 64 + tid] = F.d_mu_slots[r][c];
        }
        for (int idx = tid; idx < 512; idx += 256) {
            int d = idx >> 6, rem_v = idx & 63, r = rem_v >> 3, c = rem_v & 7;
            int si = sym_idx(r, c);
            float val = (r == c) ? F.d_lam_slots[d][si] : (0.5f * F.d_lam_slots[d][si]);
            d_lam_slots_0[bh * 512 + idx] = val;
        }
        d_v_slots_0[bh * 256 + tid] = F.d_v_slots[warp][lane];
        if (tid < 8) d_d_prev_0[bh * 8 + tid] = F.d_d_prev[tid];
    }

    if (tid < 8) d_theta_q_per_bh[bh * 8 + tid] = F.d_theta_q_loc[tid];
    if (tid == 0) d_gamma_per_bh[bh] = F.d_gamma_attn_loc;
}

// ------------------------------------------------------------------------------
// Op 2: Multi-Head Segment-Checkpointed MicroRing v1.26 (R_LOCAL=4, D_KV=32)
// ------------------------------------------------------------------------------

struct alignas(16) KVCkptV126 {
    float k_tape[MAX_M_KV][D_KV]; // 512 B
    float v_tape[MAX_M_KV][D_KV]; // 512 B
    float filled[MAX_M_KV];       // 16 B
    float ptr[MAX_M_KV];          // 16 B -> 1056 B (264 floats)
};

extern "C" __global__ void micro_ring_v126_fwd_kernel(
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
    KVCkptV126* __restrict__ ckpt_buf
) {
    int bh = blockIdx.x;
    if (bh >= B * H_cab) return;
    int b = bh / H_cab;
    int tid = threadIdx.x;
    int lane = tid & 31;
    float inv_sqrt = 1.0f / sqrtf((float)D_KV);

    __shared__ KVCkptV126 S;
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
            KVCkptV126* dst = &ckpt_buf[bh * num_chunks + c];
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

extern "C" __global__ void micro_ring_v126_bwd_kernel(
    int B, int H_cab, int T, int M, int ckpt_stride, int num_chunks,
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ g_all,
    const unsigned char* __restrict__ valid_blk,
    const KVCkptV126* __restrict__ ckpt_buf,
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
    KVCkptV126* sub_ckpt = reinterpret_cast<KVCkptV126*>(smem_raw);
    KVCkptV126* local_snaps = reinterpret_cast<KVCkptV126*>(smem_raw + (size_t)n_sub * sizeof(KVCkptV126));
    KVCkptV126* rep = reinterpret_cast<KVCkptV126*>(smem_raw + (size_t)(n_sub + 4) * sizeof(KVCkptV126));
    KVCkptV126* dS = reinterpret_cast<KVCkptV126*>(smem_raw + (size_t)(n_sub + 5) * sizeof(KVCkptV126));
    float* vec_buf = reinterpret_cast<float*>(smem_raw + (size_t)(n_sub + 6) * sizeof(KVCkptV126));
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

        const KVCkptV126* src = &ckpt_buf[bh * num_chunks + ch];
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
                KVCkptV126& pre = local_snaps[ls];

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
    _chk(lib.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"persistent_cabinet_v126.cu", 0, None, None))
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
        name="imm_persistent_cabinet_v126_ext",
        cpp_sources=[cpp_src],
        functions=["load_cubin_module", "get_kernel_func", "set_func_max_smem", "launch_kernel_raw"],
        extra_include_paths=[inc_path],
        extra_ldflags=["-lcuda"],
        with_cuda=False,
    )
    return _CPP_EXT


def _get_kernels(dev: torch.device) -> tuple[Any, dict[str, int]]:
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    maj, min_ = torch.cuda.get_device_capability(dev)
    arch = f"sm_{maj}{min_}"
    hsh = hashlib.sha256(_CUDA_V126_SRC.encode("utf-8")).hexdigest()[:16]
    key = (arch, f"{dev_idx}_{hsh}")
    if key in _MOD_CACHE:
        return _get_cpp_ext(), _MOD_CACHE[key]

    with torch.cuda.device(dev):
        _ = torch.empty(1, device=dev)
        ext = _get_cpp_ext()
        cubin = _compile_cubin_nvrtc(_CUDA_V126_SRC, arch)
        mod_ptr = ext.load_cubin_module(cubin)
        names = [
            "cabinet_v126_fwd_kernel",
            "cabinet_v126_bwd_kernel",
            "micro_ring_v126_fwd_kernel",
            "micro_ring_v126_bwd_kernel",
        ]
        fns = {nm: ext.get_kernel_func(mod_ptr, nm) for nm in names}
        ext.set_func_max_smem(fns["cabinet_v126_bwd_kernel"], 65536)
        ext.set_func_max_smem(fns["micro_ring_v126_bwd_kernel"], 65536)
    _MOD_CACHE[key] = fns
    return ext, fns


def cabinet_v126_bwd_smem_bytes(ckpt_stride: int) -> int:
    """Compute exact dynamic shared memory bytes for cabinet_v126_bwd_kernel."""
    fixed_bytes = 14128  # sizeof(BwdFixedV126)
    n_sub = (ckpt_stride + 3) // 4
    n_sub_rem = (n_sub - 1) if n_sub > 1 else 0
    sub_stride = 3632
    snap_stride = 2432
    tape_bytes = 4 * 1376
    return fixed_bytes + n_sub_rem * sub_stride + 4 * snap_stride + tape_bytes


def micro_ring_v126_bwd_smem_bytes(ckpt_stride: int) -> int:
    """Compute exact dynamic shared memory bytes for micro_ring_v126_bwd_kernel."""
    n_sub = (ckpt_stride + 3) // 4
    ckpt_bytes = 1056
    vec_bytes = 256 * 4
    return (n_sub + 6) * ckpt_bytes + vec_bytes


# ==============================================================================
# Op 1: PersistentCabinetV126Autograd
# ==============================================================================


class PersistentCabinetV126Autograd(torch.autograd.Function):
    """Segment-checkpointed 8-warp multi-head IEEE FP32 Forward + Backward v1.26 op."""

    @staticmethod
    def forward(
        ctx: Any,
        v_seq: torch.Tensor,
        v0_seq: torch.Tensor,
        v_cand: torch.Tensor,
        alpha: torch.Tensor,
        erase_logit: torch.Tensor,
        p_anc: torch.Tensor,
        route_lie: torch.Tensor,
        r_kv: torch.Tensor,
        q_read: torch.Tensor,
        valid_blk: torch.Tensor,
        torus_theta: torch.Tensor,
        g_roots: torch.Tensor,
        w_xattn_q: torch.Tensor,
        w_xattn_k: torch.Tensor,
        w_xattn_v: torch.Tensor,
        gamma_attn: torch.Tensor,
        theta_q: torch.Tensor,
        c_cb: torch.Tensor,
        p_cb: torch.Tensor,
        phi: torch.Tensor,
        psi: torch.Tensor,
        beta: torch.Tensor,
        v_prev_0: torch.Tensor | None,
        jac_prev_0: torch.Tensor | None,
        lam_last_0: torch.Tensor | None,
        mu_slots_0: torch.Tensor | None,
        lam_slots_0: torch.Tensor | None,
        v_slots_0: torch.Tensor | None,
        d_prev_0: torch.Tensor | None,
        started_0: torch.Tensor | None,
        gamma_prior: float,
        lambda_eq: float,
        damping: float,
        ckpt_stride: int,
        allow_ckpt: bool,
    ) -> tuple[torch.Tensor, ...]:
        del alpha
        enforce_strict_fp32()
        assert ckpt_stride in (8, 16, 32), f"ckpt_stride must be 8, 16, or 32; got {ckpt_stride}"
        assert v_seq.dim() == 4, f"Expected [B, H_cab, T, 32], got {tuple(v_seq.shape)}"
        dev = v_seq.device
        b, h_cab, t_len, _ = v_seq.shape
        bh = b * h_cab
        num_chunks = ((t_len + ckpt_stride - 1) // ckpt_stride) if t_len > 0 else 1

        v_seq_c = v_seq.contiguous()
        v0_seq_c = v0_seq.contiguous()
        v_cand_c = v_cand.contiguous()
        el_c = erase_logit.contiguous()
        pa_c = p_anc.contiguous()
        route_c = route_lie.contiguous()
        r_kv_c = r_kv.contiguous()
        q_read_c = q_read.contiguous()
        val_u8 = valid_blk.to(dtype=torch.uint8).contiguous()
        torus_c = torus_theta.contiguous()
        z_roots, w_roots = build_schur_buffers(g_roots)
        wq_c = w_xattn_q.contiguous()
        wk_c = w_xattn_k.contiguous()
        wv_c = w_xattn_v.contiguous()
        gam_c = gamma_attn.reshape(h_cab).contiguous()
        tq_c = theta_q.contiguous()
        ccb_c = c_cb.contiguous()
        pcb_c = p_cb.contiguous()
        phi_c = phi.contiguous()
        psi_c = psi.contiguous()
        beta_c = beta.reshape(b, h_cab, t_len).contiguous()

        has_init = v_prev_0 is not None
        if has_init:
            assert (
                jac_prev_0 is not None
                and lam_last_0 is not None
                and mu_slots_0 is not None
                and lam_slots_0 is not None
                and v_slots_0 is not None
                and d_prev_0 is not None
                and started_0 is not None
            )
            vp0_c = v_prev_0.contiguous()
            jp0_c = jac_prev_0.contiguous()
            ll0_c = lam_last_0.contiguous()
            mu0_c = mu_slots_0.contiguous()
            lam0_c = lam_slots_0.contiguous()
            vs0_c = v_slots_0.contiguous()
            dp0_c = d_prev_0.contiguous()
            st0_u8 = started_0.to(dtype=torch.uint8).contiguous()
        else:
            empty = torch.empty(0, device=dev, dtype=torch.float32)
            vp0_c = jp0_c = ll0_c = mu0_c = lam0_c = vs0_c = dp0_c = empty
            st0_u8 = torch.empty(0, device=dev, dtype=torch.uint8)

        v_hat_seq = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        v_read_seq = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        mu_read_seq = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        lam_diag_read_seq = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)

        v_prev_T = torch.empty(b, h_cab, D_STATE, device=dev, dtype=torch.float32)
        jac_prev_T = torch.empty(b, h_cab, D_STATE, K_STAGES, device=dev, dtype=torch.float32)
        lam_last_T = torch.empty(b, h_cab, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
        mu_slots_T = torch.empty(b, h_cab, K_CAB, K_STAGES, device=dev, dtype=torch.float32)
        lam_slots_T = torch.empty(b, h_cab, K_CAB, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
        v_slots_T = torch.empty(b, h_cab, K_CAB, D_STATE, device=dev, dtype=torch.float32)
        d_prev_T = torch.empty(b, h_cab, K_CAB, device=dev, dtype=torch.float32)
        started_T_u8 = torch.empty(b, h_cab, device=dev, dtype=torch.uint8)
        last_valid_t = torch.empty(bh, device=dev, dtype=torch.int32)

        save_ckpt = 1 if (allow_ckpt and any(ctx.needs_input_grad)) else 0
        if save_ckpt:
            ckpt_buf = torch.empty((bh, num_chunks, 944), device=dev, dtype=torch.float32)
        else:
            ckpt_buf = torch.empty(1, device=dev, dtype=torch.float32)

        ext, fns = _get_kernels(dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        i_args = [b, h_cab, t_len, ckpt_stride, num_chunks, int(has_init), int(save_ckpt)]
        f_args = [float(gamma_prior), float(lambda_eq), float(damping)]
        p_args = [
            v_seq_c.data_ptr(),
            v0_seq_c.data_ptr(),
            v_cand_c.data_ptr(),
            el_c.data_ptr(),
            pa_c.data_ptr(),
            ccb_c.data_ptr(),
            pcb_c.data_ptr(),
            phi_c.data_ptr(),
            psi_c.data_ptr(),
            beta_c.data_ptr(),
            route_c.data_ptr(),
            r_kv_c.data_ptr(),
            q_read_c.data_ptr(),
            val_u8.data_ptr(),
            torus_c.data_ptr(),
            z_roots.data_ptr(),
            w_roots.data_ptr(),
            wq_c.data_ptr(),
            wk_c.data_ptr(),
            wv_c.data_ptr(),
            gam_c.data_ptr(),
            tq_c.data_ptr(),
            vp0_c.data_ptr(),
            jp0_c.data_ptr(),
            ll0_c.data_ptr(),
            mu0_c.data_ptr(),
            lam0_c.data_ptr(),
            vs0_c.data_ptr(),
            dp0_c.data_ptr(),
            st0_u8.data_ptr(),
            v_hat_seq.data_ptr(),
            v_read_seq.data_ptr(),
            mu_read_seq.data_ptr(),
            lam_diag_read_seq.data_ptr(),
            v_prev_T.data_ptr(),
            jac_prev_T.data_ptr(),
            lam_last_T.data_ptr(),
            mu_slots_T.data_ptr(),
            lam_slots_T.data_ptr(),
            v_slots_T.data_ptr(),
            d_prev_T.data_ptr(),
            started_T_u8.data_ptr(),
            last_valid_t.data_ptr(),
            ckpt_buf.data_ptr(),
        ]
        with torch.cuda.device(dev):
            ext.launch_kernel_raw(fns["cabinet_v126_fwd_kernel"], stream_ptr, bh, 256, 0, i_args, f_args, p_args)

        started_T = started_T_u8.to(dtype=torch.bool)
        ctx.mark_non_differentiable(started_T)
        ctx.save_for_backward(
            v_seq_c,
            v0_seq_c,
            v_cand_c,
            el_c,
            pa_c,
            ccb_c,
            pcb_c,
            phi_c,
            psi_c,
            beta_c,
            route_c,
            r_kv_c,
            q_read_c,
            val_u8,
            torus_c,
            z_roots,
            w_roots,
            wq_c,
            wk_c,
            wv_c,
            gam_c,
            tq_c,
            ckpt_buf,
            last_valid_t,
        )
        ctx.cfg = {
            "b": b,
            "h_cab": h_cab,
            "t_len": t_len,
            "ckpt_stride": ckpt_stride,
            "num_chunks": num_chunks,
            "beta_shape": tuple(beta.shape),
            "gamma_shape": tuple(gamma_attn.shape),
            "has_init": has_init,
            "gamma_prior": float(gamma_prior),
            "lambda_eq": float(lambda_eq),
            "damping": float(damping),
            "needs_grad": tuple(ctx.needs_input_grad),
        }
        return (
            v_hat_seq,
            v_read_seq,
            mu_read_seq,
            lam_diag_read_seq,
            v_prev_T,
            jac_prev_T,
            lam_last_T,
            mu_slots_T,
            lam_slots_T,
            v_slots_T,
            d_prev_T,
            started_T,
        )

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[Any, ...]:
        enforce_strict_fp32()
        (
            v_seq_c,
            v0_seq_c,
            v_cand_c,
            el_c,
            pa_c,
            ccb_c,
            pcb_c,
            phi_c,
            psi_c,
            beta_c,
            route_c,
            r_kv_c,
            q_read_c,
            val_u8,
            torus_c,
            z_roots,
            w_roots,
            wq_c,
            wk_c,
            wv_c,
            gam_c,
            tq_c,
            ckpt_buf,
            last_valid_t,
        ) = ctx.saved_tensors
        cfg = ctx.cfg
        b = cfg["b"]
        h_cab = cfg["h_cab"]
        bh = b * h_cab
        t_len = cfg["t_len"]
        ckpt_stride = cfg["ckpt_stride"]
        num_chunks = cfg["num_chunks"]
        has_init = cfg["has_init"]
        dev = v_seq_c.device

        def _g(idx: int, shape: tuple[int, ...]) -> torch.Tensor:
            g = grad_outputs[idx]
            return g.contiguous() if g is not None else torch.zeros(shape, device=dev, dtype=torch.float32)

        d_v_hat_seq = _g(0, (b, h_cab, t_len, D_STATE))
        d_v_read_seq = _g(1, (b, h_cab, t_len, D_STATE))
        d_mu_read_seq = _g(2, (b, h_cab, t_len, K_STAGES))
        d_lam_diag_read_seq = _g(3, (b, h_cab, t_len, K_STAGES))
        d_v_prev_T = _g(4, (b, h_cab, D_STATE))
        d_jac_prev_T = _g(5, (b, h_cab, D_STATE, K_STAGES))
        d_lam_last_T = _g(6, (b, h_cab, K_STAGES, K_STAGES))
        d_mu_slots_T = _g(7, (b, h_cab, K_CAB, K_STAGES))
        d_lam_slots_T = _g(8, (b, h_cab, K_CAB, K_STAGES, K_STAGES))
        d_v_slots_T = _g(9, (b, h_cab, K_CAB, D_STATE))
        d_d_prev_T = _g(10, (b, h_cab, K_CAB))

        d_v_seq = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        d_v0_seq = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        d_v_cand = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        d_el = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        d_pa = torch.empty(b, h_cab, t_len, K_STAGES, D_STATE, device=dev, dtype=torch.float32)
        d_ccb = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        d_pcb = torch.empty(b, h_cab, t_len, K_STAGES, D_STATE, device=dev, dtype=torch.float32)
        d_phi = torch.empty(b, h_cab, t_len, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
        d_psi = torch.empty(b, h_cab, t_len, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
        d_beta = torch.empty(b, h_cab, t_len, device=dev, dtype=torch.float32)
        d_route = torch.empty(b, h_cab, t_len, K_CAB, device=dev, dtype=torch.float32)
        d_r_kv = torch.empty(b, h_cab, t_len, K_CAB, device=dev, dtype=torch.float32)
        d_q_read = torch.empty(b, h_cab, t_len, K_CAB, device=dev, dtype=torch.float32)

        d_torus_b = torch.empty(b, h_cab, 4, 16, device=dev, dtype=torch.float32)
        d_B_schur_b = torch.empty(b, h_cab, 4, D_STATE, D_STATE, device=dev, dtype=torch.float32)
        d_wq_b = torch.empty(b, h_cab, XATTN_D, D_STATE, device=dev, dtype=torch.float32)
        d_wk_b = torch.empty(b, h_cab, XATTN_D, K_STAGES, device=dev, dtype=torch.float32)
        d_wv_b = torch.empty(b, h_cab, D_STATE, K_STAGES, device=dev, dtype=torch.float32)
        d_gamma_b = torch.empty(b, h_cab, device=dev, dtype=torch.float32)
        d_tq_b = torch.empty(b, h_cab, K_STAGES, device=dev, dtype=torch.float32)

        empty = torch.empty(0, device=dev, dtype=torch.float32)
        if has_init:
            d_vp0 = torch.empty(b, h_cab, D_STATE, device=dev, dtype=torch.float32)
            d_jp0 = torch.empty(b, h_cab, D_STATE, K_STAGES, device=dev, dtype=torch.float32)
            d_ll0 = torch.empty(b, h_cab, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
            d_mu0 = torch.empty(b, h_cab, K_CAB, K_STAGES, device=dev, dtype=torch.float32)
            d_lam0 = torch.empty(b, h_cab, K_CAB, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
            d_vs0 = torch.empty(b, h_cab, K_CAB, D_STATE, device=dev, dtype=torch.float32)
            d_dp0 = torch.empty(b, h_cab, K_CAB, device=dev, dtype=torch.float32)
        else:
            d_vp0 = d_jp0 = d_ll0 = d_mu0 = d_lam0 = d_vs0 = d_dp0 = empty

        ext, fns = _get_kernels(dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        smem_bytes = cabinet_v126_bwd_smem_bytes(ckpt_stride)
        i_args = [b, h_cab, t_len, ckpt_stride, num_chunks, int(has_init)]
        f_args = [cfg["gamma_prior"], cfg["lambda_eq"], cfg["damping"]]
        p_args = [
            v_seq_c.data_ptr(),
            v0_seq_c.data_ptr(),
            v_cand_c.data_ptr(),
            el_c.data_ptr(),
            pa_c.data_ptr(),
            ccb_c.data_ptr(),
            pcb_c.data_ptr(),
            phi_c.data_ptr(),
            psi_c.data_ptr(),
            beta_c.data_ptr(),
            route_c.data_ptr(),
            r_kv_c.data_ptr(),
            q_read_c.data_ptr(),
            val_u8.data_ptr(),
            torus_c.data_ptr(),
            z_roots.data_ptr(),
            w_roots.data_ptr(),
            wq_c.data_ptr(),
            wk_c.data_ptr(),
            wv_c.data_ptr(),
            gam_c.data_ptr(),
            tq_c.data_ptr(),
            ckpt_buf.data_ptr(),
            last_valid_t.data_ptr(),
            d_v_hat_seq.data_ptr(),
            d_v_read_seq.data_ptr(),
            d_mu_read_seq.data_ptr(),
            d_lam_diag_read_seq.data_ptr(),
            d_v_prev_T.data_ptr(),
            d_jac_prev_T.data_ptr(),
            d_lam_last_T.data_ptr(),
            d_mu_slots_T.data_ptr(),
            d_lam_slots_T.data_ptr(),
            d_v_slots_T.data_ptr(),
            d_d_prev_T.data_ptr(),
            d_v_seq.data_ptr(),
            d_v0_seq.data_ptr(),
            d_v_cand.data_ptr(),
            d_el.data_ptr(),
            d_pa.data_ptr(),
            d_ccb.data_ptr(),
            d_pcb.data_ptr(),
            d_phi.data_ptr(),
            d_psi.data_ptr(),
            d_beta.data_ptr(),
            d_route.data_ptr(),
            d_r_kv.data_ptr(),
            d_q_read.data_ptr(),
            d_torus_b.data_ptr(),
            d_B_schur_b.data_ptr(),
            d_wq_b.data_ptr(),
            d_wk_b.data_ptr(),
            d_wv_b.data_ptr(),
            d_gamma_b.data_ptr(),
            d_tq_b.data_ptr(),
            d_vp0.data_ptr(),
            d_jp0.data_ptr(),
            d_ll0.data_ptr(),
            d_mu0.data_ptr(),
            d_lam0.data_ptr(),
            d_vs0.data_ptr(),
            d_dp0.data_ptr(),
        ]
        with torch.cuda.device(dev):
            ext.launch_kernel_raw(fns["cabinet_v126_bwd_kernel"], stream_ptr, bh, 256, smem_bytes, i_args, f_args, p_args)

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

        needs = cfg["needs_grad"]
        return (
            d_v_seq if needs[0] else None,
            d_v0_seq if needs[1] else None,
            d_v_cand if needs[2] else None,
            None,  # alpha (unused in J2 bilinear mode)
            d_el if needs[4] else None,
            d_pa if needs[5] else None,
            d_route if needs[6] else None,
            d_r_kv if needs[7] else None,
            d_q_read if needs[8] else None,
            None,  # valid_blk
            d_torus if needs[10] else None,
            d_g_roots if needs[11] else None,
            d_wq if needs[12] else None,
            d_wk if needs[13] else None,
            d_wv if needs[14] else None,
            d_gamma if needs[15] else None,
            d_tq if needs[16] else None,
            d_ccb if needs[17] else None,
            d_pcb if needs[18] else None,
            d_phi if needs[19] else None,
            d_psi if needs[20] else None,
            d_beta.view(cfg["beta_shape"]) if needs[21] else None,
            d_vp0 if (has_init and needs[22]) else None,
            d_jp0 if (has_init and needs[23]) else None,
            d_ll0 if (has_init and needs[24]) else None,
            d_mu0 if (has_init and needs[25]) else None,
            d_lam0 if (has_init and needs[26]) else None,
            d_vs0 if (has_init and needs[27]) else None,
            d_dp0 if (has_init and needs[28]) else None,
            None,  # started_0
            None,
            None,
            None,
            None,
            None,
        )


def persistent_cabinet_v126_autograd(
    v_seq: torch.Tensor,
    v0_seq: torch.Tensor,
    v_cand: torch.Tensor,
    alpha: torch.Tensor,
    erase_logit: torch.Tensor,
    p_anc: torch.Tensor,
    route_lie: torch.Tensor,
    r_kv: torch.Tensor,
    q_read: torch.Tensor,
    valid_blk: torch.Tensor,
    torus_theta: torch.Tensor,
    g_roots: torch.Tensor,
    w_xattn_q: torch.Tensor,
    w_xattn_k: torch.Tensor,
    w_xattn_v: torch.Tensor,
    gamma_attn: torch.Tensor,
    theta_q: torch.Tensor,
    c_cb: torch.Tensor,
    p_cb: torch.Tensor,
    phi: torch.Tensor,
    psi: torch.Tensor,
    beta: torch.Tensor,
    init_state: tuple[torch.Tensor, ...] | None = None,
    gamma_prior: float = 0.3,
    lambda_eq: float = 0.30,
    damping: float = 0.02,
    ckpt_stride: int = 16,
) -> tuple[torch.Tensor, ...]:
    """Clean Python wrapper for PersistentCabinetV126Autograd (supports 3D H=1 or 4D H>=1)."""
    unheaded = v_seq.dim() == 3
    if unheaded:
        v_seq = v_seq.unsqueeze(1)
        v0_seq = v0_seq.unsqueeze(1)
        v_cand = v_cand.unsqueeze(1)
        alpha = alpha.unsqueeze(1)
        erase_logit = erase_logit.unsqueeze(1)
        p_anc = p_anc.unsqueeze(1)
        route_lie = route_lie.unsqueeze(1)
        r_kv = r_kv.unsqueeze(1)
        q_read = q_read.unsqueeze(1)
        torus_theta = torus_theta.unsqueeze(0)
        g_roots = g_roots.unsqueeze(0)
        w_xattn_q = w_xattn_q.unsqueeze(0)
        w_xattn_k = w_xattn_k.unsqueeze(0)
        w_xattn_v = w_xattn_v.unsqueeze(0)
        gamma_attn = gamma_attn.reshape(1)
        theta_q = theta_q.unsqueeze(0)
        c_cb = c_cb.unsqueeze(1)
        p_cb = p_cb.unsqueeze(1)
        phi = phi.unsqueeze(1)
        psi = psi.unsqueeze(1)
        beta = beta.unsqueeze(1)
        if init_state is not None:
            init_state = tuple(x.unsqueeze(1) for x in init_state)

    if init_state is not None:
        vp0, jp0, ll0, mu0, lam0, vs0, dp0, st0 = init_state
    else:
        vp0 = jp0 = ll0 = mu0 = lam0 = vs0 = dp0 = st0 = None

    outs = PersistentCabinetV126Autograd.apply(
        v_seq,
        v0_seq,
        v_cand,
        alpha,
        erase_logit,
        p_anc,
        route_lie,
        r_kv,
        q_read,
        valid_blk,
        torus_theta,
        g_roots,
        w_xattn_q,
        w_xattn_k,
        w_xattn_v,
        gamma_attn,
        theta_q,
        c_cb,
        p_cb,
        phi,
        psi,
        beta,
        vp0,
        jp0,
        ll0,
        mu0,
        lam0,
        vs0,
        dp0,
        st0,
        float(gamma_prior),
        float(lambda_eq),
        float(damping),
        int(ckpt_stride),
        bool(torch.is_grad_enabled()),
    )
    if unheaded:
        return tuple(x.squeeze(1) for x in outs)
    return outs


# ==============================================================================
# Op 2: MicroRingV126Autograd
# ==============================================================================


class MicroRingV126Autograd(torch.autograd.Function):
    """Segment-checkpointed multi-head IEEE FP32 Bounded 4-Slot MicroRing op."""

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
        num_chunks = ((t_len + ckpt_stride - 1) // ckpt_stride) if t_len > 0 else 1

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
            ckpt_buf = torch.empty((bh, num_chunks, 264), device=dev, dtype=torch.float32)
        else:
            ckpt_buf = torch.empty(1, device=dev, dtype=torch.float32)

        ext, fns = _get_kernels(dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        i_args = [b, h_cab, t_len, m_kv, ckpt_stride, num_chunks, int(save_ckpt)]
        p_args = [
            q_c.data_ptr(),
            k_c.data_ptr(),
            v_c.data_ptr(),
            g_c.data_ptr(),
            val_u8.data_ptr(),
            kt0_c.data_ptr(),
            vt0_c.data_ptr(),
            f0_c.data_ptr(),
            p0_c.data_ptr(),
            out_seq.data_ptr(),
            kt_T.data_ptr(),
            vt_T.data_ptr(),
            f_T.data_ptr(),
            p_T.data_ptr(),
            ckpt_buf.data_ptr(),
        ]
        with torch.cuda.device(dev):
            ext.launch_kernel_raw(fns["micro_ring_v126_fwd_kernel"], stream_ptr, bh, 32, 0, i_args, [], p_args)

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
        smem_bytes = micro_ring_v126_bwd_smem_bytes(ckpt_stride)
        i_args = [b, h_cab, t_len, m_kv, ckpt_stride, num_chunks]
        p_args = [
            q_c.data_ptr(),
            k_c.data_ptr(),
            v_c.data_ptr(),
            g_c.data_ptr(),
            val_u8.data_ptr(),
            ckpt_buf.data_ptr(),
            d_out.data_ptr(),
            d_kt_T.data_ptr(),
            d_vt_T.data_ptr(),
            d_f_T.data_ptr(),
            d_p_T.data_ptr(),
            d_q.data_ptr(),
            d_k.data_ptr(),
            d_v.data_ptr(),
            d_g.data_ptr(),
            d_kt0.data_ptr(),
            d_vt0.data_ptr(),
            d_f0.data_ptr(),
            d_p0.data_ptr(),
        ]
        with torch.cuda.device(dev):
            ext.launch_kernel_raw(fns["micro_ring_v126_bwd_kernel"], stream_ptr, bh, 32, smem_bytes, i_args, [], p_args)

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


def micro_ring_v126_autograd(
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
    """Clean Python wrapper for MicroRingV126Autograd (supports 3D H=1 or 4D H>=1)."""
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
    outs = MicroRingV126Autograd.apply(
        q_all,
        k_all,
        v_all,
        g_all,
        valid_blk,
        k_tape_0,
        v_tape_0,
        filled_0,
        ptr_0,
        int(ckpt_stride),
        bool(torch.is_grad_enabled()),
    )
    if unheaded:
        return tuple(x.squeeze(1) for x in outs)
    return outs


# ==============================================================================
# Verification Suite (AST-Zero-Scaffold Compliant)
# ==============================================================================


def _grad_metrics(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float, float, float]:
    with torch.no_grad():
        r = (ref + 0.0).double().reshape(-1)
        g = (got + 0.0).double().reshape(-1)
        diff = r - g
        abs_val = float(torch.amax(diff.abs()).item()) if r.numel() else 0.0
        rn = float(r.norm().item())
        gn = float(g.norm().item())
        dn = float(diff.norm().item())
        denom = rn if rn > 1e-6 else 1e-6
        rel_norm = dn / denom
        if rn == 0.0 and gn == 0.0:
            cos = 1.0
        else:
            cos = float(F.cosine_similarity(r.unsqueeze(0), g.unsqueeze(0), dim=-1, eps=1e-12).item())
    return abs_val, rel_norm, cos, rn


def _make_v126_inputs(
    b: int,
    h_cab: int | None,
    t_len: int,
    dev: torch.device,
    gen: torch.Generator,
    use_init: bool = False,
    beta_const: float | None = None,
    started_val: bool | None = None,
) -> dict[str, Any]:
    unheaded = h_cab is None
    h = 1 if unheaded else h_cab
    shape_bt = (b, t_len) if unheaded else (b, h, t_len)
    shape_h = () if unheaded else (h,)

    def _r(*sz: int, scale: float = 1.0) -> torch.Tensor:
        return (scale * torch.randn(*sz, generator=gen)).to(dev).requires_grad_(True)

    v_seq = _r(*shape_bt, 32, scale=0.3)
    v0_seq = _r(*shape_bt, 32, scale=0.3)
    v_cand = _r(*shape_bt, 32, scale=0.3)
    alpha = torch.sigmoid(torch.randn(*shape_bt, 8, generator=gen)).to(dev)
    el = (-1.0 + 0.5 * torch.randn(*shape_bt, 8, generator=gen)).to(dev).requires_grad_(True)
    pa = _r(*shape_bt, 8, 32, scale=0.2)
    route_lie = torch.softmax(torch.randn(*shape_bt, 8, generator=gen), dim=-1).to(dev).requires_grad_(True)
    r_kv = torch.sigmoid(torch.randn(*shape_bt, 8, generator=gen)).to(dev).requires_grad_(True)
    q_read = torch.softmax(torch.randn(*shape_bt, 8, generator=gen), dim=-1).to(dev).requires_grad_(True)

    valid_blk = (torch.rand(b, t_len, generator=gen) > 0.15).to(dev)
    valid_blk[:, 0] = False
    valid_blk[:, -1] = False
    if t_len > 2:
        valid_blk[:, 2] = True

    torus = _r(*shape_h, 4, 16, scale=0.4)
    rs = (0.2 * torch.randn(*shape_h, 4, 32, 32, generator=gen)).to(dev)
    with torch.no_grad():
        g_roots_t = rs - rs.transpose(-1, -2)
    g_roots = g_roots_t.requires_grad_(True)
    wq = _r(*shape_h, 16, 32, scale=0.15)
    wk = _r(*shape_h, 16, 8, scale=0.15)
    wv = _r(*shape_h, 32, 8, scale=0.15)
    gam = (
        torch.full((1,), 0.12, device=dev).squeeze(0)
        if unheaded
        else (0.12 + 0.03 * torch.randn(h, generator=gen)).to(dev)
    ).requires_grad_(True)
    tq = (-0.5 + 0.4 * torch.randn(*shape_h, 8, generator=gen)).to(dev).requires_grad_(True)

    ccb = (-0.5 + 0.2 * torch.randn(*shape_bt, 8, generator=gen)).to(dev).requires_grad_(True)
    pcb = _r(*shape_bt, 8, 32, scale=0.2)
    phi = (torch.diag_embed(alpha.cpu()) + 0.08 * torch.randn(*shape_bt, 8, 8, generator=gen)).to(dev).requires_grad_(True)
    psi = _r(*shape_bt, 8, 8, scale=0.08)
    if beta_const is None:
        beta = torch.sigmoid(torch.randn(*shape_bt, generator=gen)).to(dev).requires_grad_(True)
    else:
        beta = torch.full(shape_bt, float(beta_const), device=dev, dtype=torch.float32).requires_grad_(True)

    init_state = None
    if use_init:
        sh_b = (b,) if unheaded else (b, h)
        vp0 = _r(*sh_b, 32, scale=0.2)
        jp0 = _r(*sh_b, 32, 8, scale=0.15)
        mu0 = _r(*sh_b, 8, 8, scale=0.2)
        lm = 0.2 * torch.randn(*sh_b, 8, 8, 8, generator=gen)
        lam0 = (lm @ lm.transpose(-1, -2) + 0.35 * torch.eye(8)).to(dev).requires_grad_(True)
        with torch.no_grad():
            ll0_t = lam0[..., 0, :, :].clone()
        ll0 = ll0_t.requires_grad_(True)
        vs0 = _r(*sh_b, 8, 32, scale=0.2)
        dp0 = torch.softmax(torch.randn(*sh_b, 8, generator=gen), dim=-1).to(dev).requires_grad_(True)
        if started_val is None:
            st0 = (torch.rand(*sh_b, generator=gen) > 0.4).to(dev)
        else:
            st0 = torch.full(sh_b, bool(started_val), dtype=torch.bool, device=dev)
        init_state = (vp0, jp0, ll0, mu0, lam0, vs0, dp0, st0)

    return dict(
        v_seq=v_seq,
        v0_seq=v0_seq,
        v_cand=v_cand,
        alpha=alpha,
        erase_logit=el,
        p_anc=pa,
        route_lie=route_lie,
        r_kv=r_kv,
        q_read=q_read,
        valid_blk=valid_blk,
        torus_theta=torus,
        g_roots=g_roots,
        w_xattn_q=wq,
        w_xattn_k=wk,
        w_xattn_v=wv,
        gamma_attn=gam,
        theta_q=tq,
        c_cb=ccb,
        p_cb=pcb,
        phi=phi,
        psi=psi,
        beta=beta,
        init_state=init_state,
    )


def verify_kernel_parity_v126(dev: torch.device | None = None) -> dict[str, Any]:
    """Run full v1.26 Op 1 + Op 2 parity, J2 beta==1.0 limit, beta==0.0 zero-drift, and T=2048 latency checks."""
    enforce_strict_fp32()
    if dev is None:
        dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    g_cpu = torch.Generator(device="cpu").manual_seed(20951)
    rep: dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(dev),
        "capability": list(torch.cuda.get_device_capability(dev)),
        "o1_state_bytes_h4_l2": compute_o1_state_bytes_v126(4, 2),
        "op1_parity": [],
        "op2_parity": [],
        "beta_zero_drift": {},
        "j2_beta1_limit": {},
        "repeat_and_stride": {},
        "no_grad_vram": {},
        "latency_t2048": {},
    }
    assert compute_o1_state_bytes_v126(4, 2) == 5953 * 8
    for c_st in (8, 16, 32):
        sb = cabinet_v126_bwd_smem_bytes(c_st)
        kb = micro_ring_v126_bwd_smem_bytes(c_st)
        assert sb <= 65536 and kb <= 65536

    # 1. Op 1 parity across H in {3D, 1, 2, 4}, T in {16, 64, 256}, partial pad, init_state
    op1_cases: list[tuple[int | None, int, int, bool]] = []
    for t_len in (16, 64, 256):
        for h_spec in (1, 2, 4):
            op1_cases.append((h_spec, t_len, 16, t_len == 64))
    op1_cases.append((None, 64, 16, True))
    op1_cases.append((4, 64, 8, True))
    op1_cases.append((4, 64, 32, True))

    for case_idx, (h_spec, t_len, c_st, use_init) in enumerate(op1_cases):
        b = 2 if (h_spec is not None and h_spec >= 4) else 3
        h_id = 0 if h_spec is None else h_spec
        seed_c = 20951 + t_len * 100 + h_id + (0 if c_st == 16 else c_st)
        g_case = torch.Generator(device="cpu").manual_seed(seed_c)
        inp = _make_v126_inputs(b, h_spec, t_len, dev, g_case, use_init=use_init)
        out_ref = reference_cabinet_v126_rollout(**inp)
        out_cu = persistent_cabinet_v126_autograd(**inp, ckpt_stride=c_st)
        fwd_diffs = [float(torch.amax((r.float() - g.float()).abs()).item()) for r, g in zip(out_ref[:11], out_cu[:11])]
        fwd_diff = sorted(fwd_diffs)[-1]
        assert bool(torch.equal(out_ref[11], out_cu[11]))
        assert all(bool(torch.isfinite(x).all()) for x in out_cu[:11])

        weights = [(0.2 * torch.randn(o.shape, generator=g_case)).to(dev) for o in out_ref[:11]]
        loss_ref = sum((o * w).sum() for o, w in zip(out_ref[:11], weights))
        loss_cu = sum((o * w).sum() for o, w in zip(out_cu[:11], weights))

        diff_inputs = [
            inp["v_seq"],
            inp["v0_seq"],
            inp["v_cand"],
            inp["erase_logit"],
            inp["p_anc"],
            inp["route_lie"],
            inp["r_kv"],
            inp["q_read"],
            inp["torus_theta"],
            inp["g_roots"],
            inp["w_xattn_q"],
            inp["w_xattn_k"],
            inp["w_xattn_v"],
            inp["gamma_attn"],
            inp["theta_q"],
            inp["c_cb"],
            inp["p_cb"],
            inp["phi"],
            inp["psi"],
            inp["beta"],
        ]
        names = [
            "v_seq", "v0_seq", "v_cand", "el", "pa", "route_lie", "r_kv", "q_read",
            "torus", "g_roots", "wq", "wk", "wv", "gamma_attn", "theta_q",
            "c_cb", "p_cb", "phi", "psi", "beta",
        ]
        if inp["init_state"] is not None:
            vp0, jp0, ll0, mu0, lam0, vs0, dp0, _ = inp["init_state"]
            diff_inputs += [vp0, jp0, mu0, lam0, vs0, dp0]
            names += ["vp0", "jp0", "mu0", "lam0", "vs0", "dp0"]

        gr_ref = torch.autograd.grad(loss_ref, diff_inputs, allow_unused=True)
        gr_cu = torch.autograd.grad(loss_cu, diff_inputs, allow_unused=True)
        worst_rel = 0.0
        worst_cos = 1.0
        worst_nm = ""
        for nm, r_t, g_t in zip(names, gr_ref, gr_cu):
            assert r_t is not None and g_t is not None, f"Missing grad for {nm}"
            abs_d, rel_n, cos, rn = _grad_metrics(r_t, g_t)
            if rn >= 1e-3:
                if rel_n > worst_rel:
                    worst_rel = rel_n
                    worst_nm = nm
            else:
                assert abs_d <= 1e-6, f"Near-zero grad diff {abs_d} for {nm}"
            if cos < worst_cos:
                worst_cos = cos

        assert fwd_diff <= 1e-5, f"Op1 fwd_diff={fwd_diff}"
        assert worst_rel <= 3e-5, f"Op1 worst_rel={worst_rel} ({worst_nm})"
        assert worst_cos >= 0.9999999, f"Op1 worst_cos={worst_cos}"
        h_lbl = "3D" if h_spec is None else f"H{h_spec}"
        rep["op1_parity"].append({
            "H": h_lbl, "T": t_len, "C": c_st, "init": use_init,
            "fwd_diff": fwd_diff, "max_rel_grad": worst_rel, "worst_param": worst_nm, "min_cos": worst_cos,
        })

    # 2. beta == 0.0 zero-drift check
    inp_b0 = _make_v126_inputs(2, 4, 32, dev, g_cpu, use_init=True, beta_const=0.0, started_val=True)
    with torch.no_grad():
        out_b0 = persistent_cabinet_v126_autograd(**inp_b0)
    vp0, jp0, ll0, mu0, lam0, vs0, dp0, _ = inp_b0["init_state"]
    sym_lam0 = 0.5 * (lam0 + lam0.transpose(-1, -2))
    mu_drift = float(torch.amax((out_b0[7] - mu0).abs()).item())
    lam_drift = float(torch.amax((out_b0[8] - sym_lam0).abs()).item())
    vs_drift = float(torch.amax((out_b0[9] - vs0).abs()).item())
    assert mu_drift == 0.0 and lam_drift == 0.0 and vs_drift == 0.0
    rep["beta_zero_drift"] = {"mu_drift": mu_drift, "lam_drift": lam_drift, "vs_drift": vs_drift}

    # 3. Exact J2 beta == 1.0 limit proof against persistent_cabinet_snap_autograd
    inp_j2 = _make_v126_inputs(2, 4, 64, dev, g_cpu, use_init=True, beta_const=1.0)
    vp0, jp0, ll0, mu0, lam0, vs0, dp0, st0 = inp_j2["init_state"]
    gb0 = torch.zeros_like(mu0)
    snap_init = (mu0, lam0, gb0, vp0, jp0, dp0, ll0, st0)
    out_v126 = persistent_cabinet_v126_autograd(**inp_j2)
    out_snap = persistent_cabinet_snap_autograd(
        v_seq=inp_j2["v_seq"],
        v0_seq=inp_j2["v0_seq"],
        alpha=inp_j2["alpha"],
        erase_logit=inp_j2["erase_logit"],
        p_anc=inp_j2["p_anc"],
        route_st=inp_j2["route_lie"],
        valid_blk=inp_j2["valid_blk"],
        torus_theta=inp_j2["torus_theta"],
        g_roots=inp_j2["g_roots"],
        w_xattn_q=inp_j2["w_xattn_q"],
        w_xattn_k=inp_j2["w_xattn_k"],
        w_xattn_v=inp_j2["w_xattn_v"],
        gamma_attn=inp_j2["gamma_attn"],
        theta_q=inp_j2["theta_q"],
        c_cb=inp_j2["c_cb"],
        p_cb=inp_j2["p_cb"],
        phi=inp_j2["phi"],
        psi=inp_j2["psi"],
        beta=inp_j2["beta"],
        init_state=snap_init,
        use_u1_sinks=True,
        use_mid_xattn=True,
        use_vec_riccati=True,
        use_congruent_decay=True,
        use_cayley_schur=True,
        use_josephson_snap=False,
        use_bilinear_coupling=True,
        control_mode=False,
        n_iters=1,
        ckpt_stride=16,
    )
    j2_pairs = [
        ("v_hat_seq", out_v126[0], out_snap[0]),
        ("mu_slots_T", out_v126[7], out_snap[4]),
        ("lam_slots_T", out_v126[8], out_snap[5]),
        ("v_prev_T", out_v126[4], out_snap[7]),
        ("jac_prev_T", out_v126[5], out_snap[8]),
        ("lam_last_T", out_v126[6], out_snap[3]),
        ("d_prev_T", out_v126[10], out_snap[9]),
    ]
    j2_fwd_diff = sorted([float(torch.amax((a - b_t).abs()).item()) for _, a, b_t in j2_pairs])[-1]
    assert j2_fwd_diff < 1e-5, f"J2 beta=1.0 fwd diff={j2_fwd_diff}"
    j2_ws = [(0.2 * torch.randn(a.shape, generator=g_cpu)).to(dev) for _, a, _ in j2_pairs]
    loss_126_j2 = sum((a * w).sum() for (_, a, _), w in zip(j2_pairs, j2_ws))
    loss_snap_j2 = sum((b_t * w).sum() for (_, _, b_t), w in zip(j2_pairs, j2_ws))
    shared_inps = [
        inp_j2["v_seq"], inp_j2["v0_seq"], inp_j2["erase_logit"], inp_j2["p_anc"],
        inp_j2["route_lie"], inp_j2["torus_theta"], inp_j2["g_roots"],
        inp_j2["w_xattn_q"], inp_j2["w_xattn_k"], inp_j2["w_xattn_v"],
        inp_j2["gamma_attn"], inp_j2["theta_q"], inp_j2["c_cb"], inp_j2["p_cb"],
        inp_j2["phi"], inp_j2["psi"], vp0, jp0, mu0, lam0, dp0,
    ]
    shared_nms = [
        "v_seq", "v0_seq", "el", "pa", "route_lie", "torus", "g_roots",
        "wq", "wk", "wv", "gamma_attn", "theta_q", "c_cb", "p_cb",
        "phi", "psi", "vp0", "jp0", "mu0", "lam0", "dp0",
    ]
    g_126 = torch.autograd.grad(loss_126_j2, shared_inps, allow_unused=True)
    g_snap = torch.autograd.grad(loss_snap_j2, shared_inps, allow_unused=True)
    j2_worst_rel = 0.0
    j2_worst_cos = 1.0
    j2_worst_nm = ""
    for nm, g1, g2 in zip(shared_nms, g_126, g_snap):
        assert g1 is not None and g2 is not None
        abs_d, rel_n, cos, rn = _grad_metrics(g1, g2)
        if rn >= 1e-3 and rel_n > j2_worst_rel:
            j2_worst_rel = rel_n
            j2_worst_nm = nm
        if cos < j2_worst_cos:
            j2_worst_cos = cos
    assert j2_worst_rel < 1e-5 and j2_worst_cos >= 0.9999999
    rep["j2_beta1_limit"] = {
        "fwd_diff": j2_fwd_diff, "max_rel_grad": j2_worst_rel, "worst_param": j2_worst_nm, "min_cos": j2_worst_cos,
    }

    # 4. Op 2 parity across H in {3D, 1, 2, 4}, T in {16, 64, 256}
    for h_spec in (None, 1, 2, 4):
        for t_kv in (16, 64, 256):
            if h_spec in (1, 2) and t_kv == 16:
                continue
            b_kv, m_kv = 2, R_LOCAL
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

            outs_ref = reference_micro_ring_v126(qk, kk, vk, gk, val_kv, kt0, vt0, f0, p0)
            outs_cu = micro_ring_v126_autograd(qk, kk, vk, gk, val_kv, kt0, vt0, f0, p0, ckpt_stride=16)
            fwd_diff = sorted([float(torch.amax((r - g).abs()).item()) for r, g in zip(outs_ref, outs_cu)])[-1]
            ws = [torch.randn(o.shape, generator=g_cpu).to(dev) for o in outs_ref]
            kv_inps = (qk, kk, vk, gk, kt0, vt0, f0, p0)
            gr_ref = torch.autograd.grad(sum((o * w).sum() for o, w in zip(outs_ref, ws)), kv_inps)
            gr_cu = torch.autograd.grad(sum((o * w).sum() for o, w in zip(outs_cu, ws)), kv_inps)
            worst_rel = sorted([_grad_metrics(r, g)[1] for r, g in zip(gr_ref, gr_cu)])[-1]
            min_cos = sorted([_grad_metrics(r, g)[2] for r, g in zip(gr_ref, gr_cu)])[0]
            assert fwd_diff <= 1e-5 and worst_rel <= 3e-5 and min_cos >= 0.9999999
            h_lbl = "3D" if h_spec is None else f"H{h_spec}"
            rep["op2_parity"].append({"H": h_lbl, "T": t_kv, "fwd_diff": fwd_diff, "max_rel_grad": worst_rel, "min_cos": min_cos})

    # 5. Repeat backward bit-identity + no_grad 0 B ckpt check
    inp_r = _make_v126_inputs(2, 4, 128, dev, g_cpu, use_init=True)
    vp0, jp0, ll0, mu0, lam0, vs0, dp0, _ = inp_r["init_state"]
    inps_r = (
        inp_r["v_seq"], inp_r["v0_seq"], inp_r["v_cand"], inp_r["erase_logit"], inp_r["p_anc"],
        inp_r["route_lie"], inp_r["r_kv"], inp_r["q_read"], inp_r["torus_theta"], inp_r["g_roots"],
        inp_r["w_xattn_q"], inp_r["w_xattn_k"], inp_r["w_xattn_v"], inp_r["gamma_attn"], inp_r["theta_q"],
        inp_r["c_cb"], inp_r["p_cb"], inp_r["phi"], inp_r["psi"], inp_r["beta"],
        vp0, jp0, mu0, lam0, vs0, dp0,
    )
    o1 = persistent_cabinet_v126_autograd(**inp_r, ckpt_stride=16)
    wl = torch.randn(o1[0].shape, generator=g_cpu).to(dev) + torch.randn(o1[1].shape, generator=g_cpu).to(dev)
    loss_rep = (o1[0] * wl).sum() + (o1[1] * wl).sum() + o1[2].sum() + o1[3].sum()
    g1 = torch.autograd.grad(loss_rep, inps_r, retain_graph=True)
    g2 = torch.autograd.grad(loss_rep, inps_r)
    rep_diff = sorted([float(torch.amax((a - b_g).abs()).item()) for a, b_g in zip(g1, g2)])[-1]
    assert rep_diff == 0.0

    qk_r = torch.randn(2, 4, 128, D_KV, device=dev, requires_grad=True)
    kk_r = torch.randn(2, 4, 128, D_KV, device=dev, requires_grad=True)
    vk_r = torch.randn(2, 4, 128, D_KV, device=dev, requires_grad=True)
    gk_r = torch.sigmoid(torch.randn(2, 4, 128, 1, device=dev)).requires_grad_(True)
    vb_r = torch.ones(2, 128, dtype=torch.bool, device=dev)
    kt0_r = torch.zeros(2, 4, R_LOCAL, D_KV, device=dev, requires_grad=True)
    vt0_r = torch.zeros(2, 4, R_LOCAL, D_KV, device=dev, requires_grad=True)
    f0_r = torch.ones(2, 4, R_LOCAL, device=dev, requires_grad=True)
    p0_r = torch.softmax(torch.zeros(2, 4, R_LOCAL, device=dev), dim=-1).requires_grad_(True)
    okv = micro_ring_v126_autograd(qk_r, kk_r, vk_r, gk_r, vb_r, kt0_r, vt0_r, f0_r, p0_r, ckpt_stride=16)
    gk1 = torch.autograd.grad(okv[0].sum(), (qk_r, kk_r, vk_r, gk_r, kt0_r, vt0_r, f0_r, p0_r), retain_graph=True)
    gk2 = torch.autograd.grad(okv[0].sum(), (qk_r, kk_r, vk_r, gk_r, kt0_r, vt0_r, f0_r, p0_r))
    kv_rep_diff = sorted([float(torch.amax((a - b_g).abs()).item()) for a, b_g in zip(gk1, gk2)])[-1]
    assert kv_rep_diff == 0.0
    rep["repeat_and_stride"] = {"op1_repeat_diff": rep_diff, "op2_repeat_diff": kv_rep_diff}

    ng_peak: dict[str, int] = {}
    with torch.no_grad():
        inp_ng = _make_v126_inputs(4, 4, 1024, dev, g_cpu, use_init=False)
        _ = persistent_cabinet_v126_autograd(**inp_ng, ckpt_stride=8)
        torch.cuda.synchronize(dev)
        for c_st in (8, 32):
            torch.cuda.reset_peak_memory_stats(dev)
            base_ng = torch.cuda.memory_allocated(dev)
            o_ng = persistent_cabinet_v126_autograd(**inp_ng, ckpt_stride=c_st)
            torch.cuda.synchronize(dev)
            ng_peak[f"cab_C{c_st}"] = int(torch.cuda.max_memory_allocated(dev) - base_ng)
            del o_ng

        qk_ng = torch.randn(4, 4, 1024, D_KV, device=dev)
        kk_ng = torch.randn(4, 4, 1024, D_KV, device=dev)
        vk_ng = torch.randn(4, 4, 1024, D_KV, device=dev)
        gk_ng = torch.sigmoid(torch.randn(4, 4, 1024, 1, device=dev))
        vb_ng = torch.ones(4, 1024, dtype=torch.bool, device=dev)
        kt0_ng = torch.zeros(4, 4, MAX_M_KV, D_KV, device=dev)
        vt0_ng = torch.zeros(4, 4, MAX_M_KV, D_KV, device=dev)
        f0_ng = torch.zeros(4, 4, MAX_M_KV, device=dev)
        p0_ng = torch.cat([torch.ones(4, 4, 1, device=dev), torch.zeros(4, 4, MAX_M_KV - 1, device=dev)], dim=-1)
        _ = micro_ring_v126_autograd(qk_ng, kk_ng, vk_ng, gk_ng, vb_ng, kt0_ng, vt0_ng, f0_ng, p0_ng, ckpt_stride=8)
        torch.cuda.synchronize(dev)
        for c_st in (8, 32):
            torch.cuda.reset_peak_memory_stats(dev)
            base_ng = torch.cuda.memory_allocated(dev)
            o_kv = micro_ring_v126_autograd(qk_ng, kk_ng, vk_ng, gk_ng, vb_ng, kt0_ng, vt0_ng, f0_ng, p0_ng, ckpt_stride=c_st)
            torch.cuda.synchronize(dev)
            ng_peak[f"kv_C{c_st}"] = int(torch.cuda.max_memory_allocated(dev) - base_ng)
            del o_kv
    cab_delta = ng_peak["cab_C8"] - ng_peak["cab_C32"]
    kv_delta = ng_peak["kv_C8"] - ng_peak["kv_C32"]
    assert cab_delta == 0 and kv_delta == 0
    rep["no_grad_vram"] = {"cab_delta": cab_delta, "kv_delta": kv_delta}

    # 6. T=2048 B=1 (H=4, L=2 equivalent kernel 2x) no_grad latency
    with torch.no_grad():
        inp_lat = _make_v126_inputs(1, 4, 2048, dev, g_cpu, use_init=False)
        for _ in range(2):
            _ = persistent_cabinet_v126_autograd(**inp_lat, ckpt_stride=16)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(5):
            _ = persistent_cabinet_v126_autograd(**inp_lat, ckpt_stride=16)
            _ = persistent_cabinet_v126_autograd(**inp_lat, ckpt_stride=16)
        torch.cuda.synchronize(dev)
        ms_per_q = (time.perf_counter() - t0) * 1000.0 / 5.0
    rep["latency_t2048"] = {"b1_h4_l2_ms_per_q": ms_per_q}
    return rep
