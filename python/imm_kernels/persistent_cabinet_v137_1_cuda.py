"""Segment-Checkpointed Single-Kernel 8-Warp IEEE FP32 CUDA C++ Kernel for IMM v1.37.1.1.

Upgrade 1 In-Kernel 4-Bank 5D-Free Fusion (Zero 5D p_anc/p_cb/phi/psi allocations) +
True +1 Headcount Occupancy Clicker + 9-Way Booth/Standing-Room Bar Sink (+0 B state) +
Fire-Marshal Door Backpressure + Rational Micro-Leak Envelope +
Scalar rho_persist Short-Term Fade + Anchor Pullback + Linear-O(g) Rational Unit-Key Write +
Register-Resident KV -> Serial Intra-Kernel Coupling (v0_eff = v0_seq + W_kv2lie @ v_kv_t) ->
J2 Lie-Belief Spine + Single IEKF + Activity-Gated Congruent Decay + 8x8 Lie-Cabinet Slots
`el` for Midpoint XAttn inside a single 8-warp CUDA kernel pair
(blockDim.x = 256, gridDim.x = B * H_cab) + Upgrade 3 Lossless Upper-Triangular SPD
`Lambda` Packing (2,004 B / head / layer).

Exact O(1) Persistent State = 2,004 B / head / layer:
  * Part B (1,572 B/head): phi (4 B) + occ[8] (32 B) + K_mem[8][16] (512 B) + V_mem[8][32] (1,024 B)
  * Part A (432 B/head): el[8][8] (256 B) + mu[8] (32 B) + Lambda_utri[36] (144 B)
  * Transient (v_prev, jac_prev, started) stay strictly inside rollout/ckpt scratchpad.

Strict Governance:
  * Strict IEEE FP32 (allow_tf32=False, zero fast-math flags or intrinsics).
  * NVRTC runtime CUBIN compilation targeting current GPU arch (sm_86 / sm_120).
  * Zero cross-block atomicAdd; deterministic float64 -> float32 param grad reduction.
  * 4 B placeholder ckpt_buf under torch.no_grad() (0 B ckpt delta).
  * Backward static SMEM = 0 B and dynamic SMEM <= 49,152 B at C=16.
  * AST zero-scaffold compliant (zero clamp/min/max/round/floor/masked_fill/logdet/slogdet/detach,
    zero fmaxf/fminf in CUDA, smooth algebra only).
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
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ast
import ctypes
import hashlib
import json
import math
import pathlib
import time
import weakref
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

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

D_STATE = 32
K_STAGES = 8
K_CAB = 8
D_KEY = 16
D_VAL = 32
XATTN_D = 16
PI_OVER_4 = 0.7853981633974483

PUBLIC_BEAT_CLAIM = False
IS_GENERAL_MODEL = False
STD_DDOF = 1
O1_BYTES_PER_HEAD = 2004
_SPD8_UTRI_DIM = 36
_SPD8_UTRI_PAIRS = tuple((i, j) for i in range(K_STAGES) for j in range(i, K_STAGES))
_SPD8_PACK_FLAT_LIST = tuple(i * K_STAGES + j for i, j in _SPD8_UTRI_PAIRS)
_SPD8_PAIR_TO_UTRI = {pair: idx for idx, pair in enumerate(_SPD8_UTRI_PAIRS)}
_SPD8_UNPACK_FLAT_LIST = tuple(
    _SPD8_PAIR_TO_UTRI[(i, j) if i <= j else (j, i)]
    for i in range(K_STAGES)
    for j in range(K_STAGES)
)

_CPP_EXT: Any = None
_MOD_CACHE: dict[tuple[str, int, str], dict[str, int]] = {}
_SCHUR_CACHE: dict[tuple[int, str], tuple[Any, int, torch.Tensor, torch.Tensor]] = {}
_UTRI_PACK_IDX_CACHE: dict[str, torch.Tensor] = {}
_UTRI_UNPACK_IDX_CACHE: dict[str, torch.Tensor] = {}


def _get_utri_pack_idx(device: torch.device) -> torch.Tensor:
    key = str(device)
    t = _UTRI_PACK_IDX_CACHE.get(key)
    if t is None:
        t = torch.tensor(_SPD8_PACK_FLAT_LIST, device=device, dtype=torch.long)
        _UTRI_PACK_IDX_CACHE[key] = t
    return t


def _get_utri_unpack_idx(device: torch.device) -> torch.Tensor:
    key = str(device)
    t = _UTRI_UNPACK_IDX_CACHE.get(key)
    if t is None:
        t = torch.tensor(_SPD8_UNPACK_FLAT_LIST, device=device, dtype=torch.long)
        _UTRI_UNPACK_IDX_CACHE[key] = t
    return t


def pack_spd8_upper(lam_64: torch.Tensor) -> torch.Tensor:
    """Losslessly pack symmetric 8x8 tensor [..., 8, 8] or [..., 64] into [..., 36] row-major upper triangle."""
    if lam_64.dim() >= 2 and lam_64.shape[-2:] == (K_STAGES, K_STAGES):
        lam_flat = lam_64.reshape(*lam_64.shape[:-2], K_STAGES * K_STAGES)
    elif lam_64.dim() >= 1 and lam_64.shape[-1] == K_STAGES * K_STAGES:
        lam_8x8 = lam_64.reshape(*lam_64.shape[:-1], K_STAGES, K_STAGES)
        lam_flat = lam_8x8.reshape(*lam_64.shape[:-1], K_STAGES * K_STAGES)
    else:
        raise ValueError(
            f"pack_spd8_upper expects shape [..., 8, 8] or [..., 64], got {tuple(lam_64.shape)}"
        )
    return torch.index_select(lam_flat, -1, _get_utri_pack_idx(lam_64.device))


def unpack_spd8_upper(lam_utri_36: torch.Tensor) -> torch.Tensor:
    """Losslessly unpack 36 upper-triangular values [..., 36] back into symmetric [..., 8, 8]."""
    if lam_utri_36.dim() < 1 or lam_utri_36.shape[-1] != _SPD8_UTRI_DIM:
        raise ValueError(
            f"unpack_spd8_upper expects shape [..., 36], got {tuple(lam_utri_36.shape)}"
        )
    flat = torch.index_select(lam_utri_36, -1, _get_utri_unpack_idx(lam_utri_36.device))
    return flat.reshape(*lam_utri_36.shape[:-1], K_STAGES, K_STAGES)


def _get_schur_buffers_cached(g_roots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    key = (id(g_roots), str(g_roots.device))
    ver = int(g_roots._version)
    hit = _SCHUR_CACHE.get(key)
    if hit is not None:
        wr, cached_ver, z_buf, w_buf = hit
        if wr() is g_roots and cached_ver == ver:
            return z_buf, w_buf
    z_buf, w_buf = build_schur_buffers(g_roots)
    if len(_SCHUR_CACHE) > 128:
        _SCHUR_CACHE.clear()
    _SCHUR_CACHE[key] = (weakref.ref(g_roots), ver, z_buf, w_buf)
    return z_buf, w_buf


def enforce_strict_fp32() -> None:
    """Enforce strict IEEE FP32 and deterministic execution across CUDA matmul and cuDNN."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def compute_o1_state_bytes_v137_1(h_cab: int, l_cab: int = 1) -> int:
    """Return exact O(1) persistent state bytes per token stream for IMM v1.37.1.1 (2,004 B/head/layer)."""
    return O1_BYTES_PER_HEAD * int(h_cab) * int(l_cab)


# ==============================================================================
# Pure-PyTorch FP64-Internal Mathematical Reference (B <= 2, T <= 32 Parity)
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


def _ref_congruent_decay_a(
    lam: torch.Tensor,
    theta_q: torch.Tensor,
    a_t: torch.Tensor,
    lambda_eq: float,
) -> torch.Tensor:
    out_dt = lam.dtype
    lam64 = lam.to(dtype=torch.float64)
    lam_sym = 0.5 * (lam64 + lam64.transpose(-1, -2))
    tq64 = theta_q.to(dtype=torch.float64)
    at64 = a_t.to(dtype=torch.float64).view(-1, 1)
    d_q = 0.5 * (1.0 + tq64 * torch.rsqrt(1.0 + tq64 * tq64))
    d_eff = 1.0 - at64 * (1.0 - d_q.unsqueeze(0))
    lam_pred = d_eff.unsqueeze(1) * lam_sym * d_eff.unsqueeze(2)
    lam_pred = lam_pred + torch.diag_embed((1.0 - d_eff * d_eff) * float(lambda_eq))
    return (0.5 * (lam_pred + lam_pred.transpose(-1, -2))).to(dtype=out_dt)


def _ref_monoid_step_v136(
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
    a_t: torch.Tensor,
    el_slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP64-internal reference for the J2 8-stage affine monoid + XAttn over el."""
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
    a_v = a_t.to(dtype=dt).view(b, 1)
    el_slots = el_slots.to(dtype=dt)

    gens = torch.cat([_ref_torus_generators(torus_theta), g_roots], dim=0)
    theta = a_v * torch.bmm(phi, m.unsqueeze(-1)).squeeze(-1)
    sig_e = torch.sigmoid(erase_logit + torch.bmm(psi, m.unsqueeze(-1)).squeeze(-1))
    erase_eff = a_v * sig_e

    th_m = torch.tanh(m)
    dth_dm = 1.0 - th_m * th_m
    half_a = 0.5 * a_v.unsqueeze(-1)
    p_eff = p_anc + half_a * th_m.unsqueeze(-1) * p_cb
    dp_dm = half_a * dth_dm.unsqueeze(-1) * p_cb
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
        d_theta_k = a_v * phi[:, k, :]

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
            kp = F.linear(el_slots, w_xattn_k)
            vp = F.linear(el_slots, w_xattn_v)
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


def _ref_cayley_rot32(v_mem: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Apply 16 pairwise 2x2 Cayley rotations to v_mem [B, 8, 32] with tau [B, 16]."""
    b = v_mem.shape[0]
    vp = v_mem.view(b, K_CAB, 16, 2)
    ve = vp[..., 0]
    vo = vp[..., 1]
    t = tau.unsqueeze(1)
    inv = 1.0 / (1.0 + t * t)
    ca = (1.0 - t * t) * inv
    sa = 2.0 * t * inv
    rot_e = ca * ve - sa * vo
    rot_o = sa * ve + ca * vo
    return torch.stack([rot_e, rot_o], dim=-1).view(b, K_CAB, D_VAL)


def _reference_cabinet_v136_head(
    v_seq: torch.Tensor,
    v0_seq: torch.Tensor,
    erase_logit: torch.Tensor,
    p_anc: torch.Tensor,
    c_cb: torch.Tensor,
    p_cb: torch.Tensor,
    phi: torch.Tensor,
    psi: torch.Tensor,
    route_lie: torch.Tensor,
    z_patron: torch.Tensor,
    z_vip: torch.Tensor,
    z_turn: torch.Tensor,
    theta_C: torch.Tensor,
    theta_kappa: torch.Tensor,
    theta_vip: torch.Tensor,
    eta_vip: torch.Tensor,
    b_bar: torch.Tensor,
    b_open: torch.Tensor,
    k_t: torch.Tensor,
    q_t: torch.Tensor,
    v_t: torch.Tensor,
    z_slot: torch.Tensor,
    z_read: torch.Tensor,
    theta_rho: torch.Tensor,
    kappa_ptr: torch.Tensor,
    gamma_t: torch.Tensor,
    u_slot: torch.Tensor,
    w_kv2lie: torch.Tensor,
    k_mem_0: torch.Tensor,
    v_mem_0: torch.Tensor,
    phi_0: torch.Tensor | None,
    occ_0: torch.Tensor | None,
    a_raw_override: torch.Tensor | None,
    valid_blk: torch.Tensor,
    torus_theta: torch.Tensor,
    g_roots: torch.Tensor,
    w_xattn_q: torch.Tensor,
    w_xattn_k: torch.Tensor,
    w_xattn_v: torch.Tensor,
    gamma_attn: torch.Tensor,
    theta_q: torch.Tensor,
    init_state: tuple[torch.Tensor, ...] | None = None,
    gamma_prior: float = 0.3,
    lambda_eq: float = 0.30,
    damping: float = 0.02,
    temp_r: float = 1.0,
    k_anchor_0: torch.Tensor | None = None,
    rho_persist: float = 1.0,
) -> tuple[torch.Tensor, ...]:
    b, t_len, _ = v_seq.shape
    dev, out_dt = v_seq.device, v_seq.dtype
    dt = torch.float64
    fp = float(rho_persist)
    assert 0.0 < fp <= 1.0, f"rho_persist must be in (0, 1], got {rho_persist}"
    fp2 = fp * fp
    alpha_p = 1.0 - fp
    one_m_fp2 = 1.0 - fp2

    eye_k = torch.eye(K_STAGES, device=dev, dtype=dt)
    g_eye = float(gamma_prior) * eye_k.view(1, K_STAGES, K_STAGES)
    slot_angles = PI_OVER_4 * torch.arange(K_CAB, device=dev, dtype=dt).view(1, K_CAB)

    rho_h = torch.sigmoid(theta_rho.to(dtype=dt))
    kap64 = kappa_ptr.to(dtype=dt)
    wkv2lie64 = w_kv2lie.to(dtype=dt)
    c_h = 8.0 * torch.sigmoid(theta_C.to(dtype=dt))
    kappa_m = torch.log1p(torch.exp(theta_kappa.to(dtype=dt)))
    gamma_vip = torch.log1p(torch.exp(theta_vip.to(dtype=dt)))
    eta_vip64 = eta_vip.to(dtype=dt)
    b_bar64 = b_bar.to(dtype=dt)
    b_open64 = b_open.to(dtype=dt)

    k_mem = k_mem_0.to(dtype=dt)
    if k_mem.dim() == 2:
        k_mem = k_mem.unsqueeze(0).expand(b, K_CAB, D_KEY).clone()
    if k_anchor_0 is None:
        k_anchor = k_mem
    else:
        k_anchor = k_anchor_0.to(dtype=dt)
        if k_anchor.dim() == 2:
            k_anchor = k_anchor.unsqueeze(0).expand(b, K_CAB, D_KEY).clone()
    v_mem = v_mem_0.to(dtype=dt)
    if v_mem.dim() == 2:
        v_mem = v_mem.unsqueeze(0).expand(b, K_CAB, D_VAL).clone()
    if phi_0 is not None:
        phi_ptr = phi_0.to(dtype=dt).reshape(-1)
        if phi_ptr.numel() == 1:
            phi_ptr = phi_ptr.expand(b).clone()
    else:
        phi_ptr = torch.zeros(b, device=dev, dtype=dt)
    if occ_0 is not None:
        occ = occ_0.to(dtype=dt)
        if occ.dim() == 1:
            occ = occ.unsqueeze(0).expand(b, K_CAB).clone()
    else:
        occ = torch.zeros(b, K_CAB, device=dev, dtype=dt)

    if init_state is None:
        el = torch.zeros(b, K_CAB, K_STAGES, device=dev, dtype=dt)
        mu = torch.zeros(b, K_STAGES, device=dev, dtype=dt)
        lam = g_eye.expand(b, K_STAGES, K_STAGES).clone()
        v_prev = torch.zeros(b, D_STATE, device=dev, dtype=dt)
        jac_prev = torch.zeros(b, D_STATE, K_STAGES, device=dev, dtype=dt)
        started = torch.zeros(b, dtype=torch.bool, device=dev)
    elif len(init_state) == 3:
        el0, mu0, lam0 = init_state
        el = el0.to(dtype=dt)
        mu = mu0.to(dtype=dt)
        lam = lam0.to(dtype=dt)
        lam = 0.5 * (lam + lam.transpose(-1, -2))
        v_prev = torch.zeros(b, D_STATE, device=dev, dtype=dt)
        jac_prev = torch.zeros(b, D_STATE, K_STAGES, device=dev, dtype=dt)
        started = torch.zeros(b, dtype=torch.bool, device=dev)
    else:
        el0, mu0, lam0, vp0, jp0, st0 = init_state
        el = el0.to(dtype=dt)
        mu = mu0.to(dtype=dt)
        lam = lam0.to(dtype=dt)
        lam = 0.5 * (lam + lam.transpose(-1, -2))
        v_prev = vp0.to(dtype=dt)
        jac_prev = jp0.to(dtype=dt)
        started = st0.to(dtype=torch.bool)

    zero_b = torch.zeros(b, device=dev, dtype=dt)
    zero_slots = torch.zeros(b, K_CAB, device=dev, dtype=dt)
    zero_stages = torch.zeros(b, K_STAGES, device=dev, dtype=dt)
    lam_eq_vec = torch.full((b, K_STAGES), float(lambda_eq), device=dev, dtype=dt)
    v_hats = []
    mu_reads = []
    lam_diag_reads = []
    v_kvs = []
    a_t_list = []
    r_writes = []
    p_reads = []
    backpressures = []
    r_bars = []

    for t in range(t_len):
        val_t = valid_blk[:, t].to(dtype=torch.bool)
        if not bool(val_t.any()):
            v_hats.append(v_seq[:, t])
            mu_reads.append(zero_stages)
            lam_diag_reads.append(lam_eq_vec)
            v_kvs.append(v_t[:, t])
            a_t_list.append(zero_b)
            r_writes.append(zero_slots)
            p_reads.append(zero_slots)
            backpressures.append(zero_b)
            r_bars.append(zero_b)
            continue

        # Short-term L0 fade + K_anchor pullback (bit-exact identity when rho_persist == 1.0)
        v_faded = fp * v_mem
        occ_faded = fp * occ
        mu_faded = fp * mu
        el_faded = fp * el
        lam_faded = fp2 * lam + one_m_fp2 * (0.35 * eye_k.unsqueeze(0))
        k_mix = fp * k_mem + alpha_p * k_anchor
        k_inv_r = torch.rsqrt((k_mix * k_mix).sum(dim=-1, keepdim=True) + 1e-6)
        k_nrm = k_mix * k_inv_r
        k_faded = k_mem + alpha_p * (k_nrm - k_mem)

        occ = torch.where(val_t.view(b, 1), occ_faded, occ)
        v_mem = torch.where(val_t.view(b, 1, 1), v_faded, v_mem)
        k_mem = torch.where(val_t.view(b, 1, 1), k_faded, k_mem)
        mu = torch.where(val_t.view(b, 1), mu_faded, mu)
        el = torch.where(val_t.view(b, 1, 1), el_faded, el)
        lam = torch.where(val_t.view(b, 1, 1), lam_faded, lam)

        # Fire-Marshal Door Backpressure & Rational Micro-Leak Envelope
        o_prev = occ.sum(dim=-1)
        p_prev = kappa_m * torch.log1p(torch.exp(o_prev - c_h))
        if a_raw_override is not None:
            a_raw = a_raw_override[:, t].to(dtype=dt).reshape(b)
        else:
            u_a = z_patron[:, t].to(dtype=dt).reshape(b) + b_open64 - p_prev
            sig_ua = torch.sigmoid(u_a)
            a_raw = sig_ua * sig_ua
        at = (1.05 * a_raw * a_raw) / (a_raw + 0.05)

        # Part B FIRST: VIP Booth Shielding + Occupancy + Phase-pointer Cayley KV
        phi_cand = phi_ptr + PI_OVER_4 * at * rho_h
        kt = k_t[:, t].to(dtype=dt)
        qt = q_t[:, t].to(dtype=dt)
        vt = v_t[:, t].to(dtype=dt)
        zs_t = z_slot.to(dtype=dt).unsqueeze(0).expand(b, K_CAB) if z_slot.dim() == 1 else z_slot[:, t].to(dtype=dt)
        zr_t = z_read.to(dtype=dt).unsqueeze(0).expand(b, K_CAB) if z_read.dim() == 1 else z_read[:, t].to(dtype=dt)
        gam_t = (
            gamma_t.to(dtype=dt).expand(b)
            if gamma_t.dim() == 0
            else (
                gamma_t.to(dtype=dt).view(1).expand(b)
                if gamma_t.dim() == 1 and gamma_t.shape[0] == 1
                else gamma_t[:, t].to(dtype=dt).reshape(b)
            )
        )
        ut = u_slot.to(dtype=dt).unsqueeze(0).expand(b, D_KEY) if u_slot.dim() == 1 else u_slot[:, t].to(dtype=dt)

        v_vip = torch.sigmoid(z_vip[:, t].to(dtype=dt).reshape(b))
        logit_booth = (
            zs_t
            + kap64 * torch.cos(phi_cand.unsqueeze(1) - slot_angles)
            + eta_vip64 * (2.0 * v_vip.unsqueeze(1) - 1.0)
            - gamma_vip * occ
        )
        logit_bar = b_bar64.view(1, 1).expand(b, 1)
        probs9 = torch.softmax(torch.cat([logit_booth, logit_bar], dim=-1), dim=-1)
        r_s = probs9[:, :K_CAB]
        r_bar = probs9[:, K_CAB]
        g_kv = at.view(b, 1) * r_s

        delta_turn = 0.25 * torch.sigmoid(z_turn[:, t].to(dtype=dt).reshape(b))
        turn_s = at.view(b, 1) * delta_turn.view(b, 1) * (1.0 - r_s) * (1.0 - 0.85 * occ)
        o_tilde_s = (1.0 - turn_s) * occ
        occ_cand = o_tilde_s + g_kv * (1.0 - o_tilde_s)

        k_centered = kt - kt.mean(dim=-1, keepdim=True)
        k_unit = k_centered * torch.rsqrt((k_centered * k_centered).sum(dim=-1, keepdim=True) + 1e-6)
        k_blend = (1.0 - g_kv.unsqueeze(-1)) * k_mem + g_kv.unsqueeze(-1) * k_unit.unsqueeze(1)
        k_normed = k_blend * torch.rsqrt((k_blend * k_blend).sum(dim=-1, keepdim=True) + 1e-6)
        eta_k = (1.02 * g_kv) / (g_kv + 0.02)
        k_cand = k_mem + eta_k.unsqueeze(-1) * (k_normed - k_mem)

        tau = 0.5 * (at * gam_t).view(b, 1) * ut
        v_rot = _ref_cayley_rot32(v_mem, tau)
        v_cand = (1.0 - g_kv.unsqueeze(-1)) * v_rot + g_kv.unsqueeze(-1) * vt.unsqueeze(1)

        logit_r = torch.einsum("bd,bsd->bs", qt, k_cand) * float(temp_r) + zr_t
        p_read = torch.softmax(logit_r, dim=-1)
        v_kv_t = torch.einsum("bs,bsd->bd", p_read, v_cand)

        phi_ptr = torch.where(val_t, phi_cand, phi_ptr)
        occ = torch.where(val_t.view(b, 1), occ_cand, occ)
        k_mem = torch.where(val_t.view(b, 1, 1), k_cand, k_mem)
        v_mem = torch.where(val_t.view(b, 1, 1), v_cand, v_mem)

        # Serial Intra-Kernel Coupling KV -> W_{kv2lie} -> J2
        v0_eff = v0_seq[:, t].to(dtype=dt) + torch.einsum("dj,bj->bd", wkv2lie64, v_kv_t)

        # Part A SECOND: IEKF + Congruent Decay + 8-stage Affine Monoid
        cont = started & val_t
        rt = route_lie[:, t].to(dtype=dt)
        if bool(cont.any()):
            lam_pred = _ref_congruent_decay_a(lam, theta_q, at, lambda_eq)
            err = v_seq[:, t].to(dtype=dt) - v_prev
            jtr = at.view(b, 1) * torch.einsum("bdk,bd->bk", jac_prev, err)
            jtj = at.view(b, 1, 1) * torch.einsum("bdk,bdl->bkl", jac_prev, jac_prev)
            lam_new = 0.5 * ((lam_pred + jtj) + (lam_pred + jtj).transpose(-1, -2))
            delta = torch.linalg.solve(lam_new + float(damping) * eye_k.unsqueeze(0), jtr.unsqueeze(-1)).squeeze(-1)
            mu_upd = mu + delta
            el_upd = el + rt.unsqueeze(-1) * delta.unsqueeze(1)
            mu = torch.where(cont.view(b, 1), mu_upd, mu)
            el = torch.where(cont.view(b, 1, 1), el_upd, el)
            lam = torch.where(cont.view(b, 1, 1), lam_new, lam)

        mu_read_t = torch.where(val_t.view(b, 1), mu, zero_stages)
        lam_diag_t = torch.where(val_t.view(b, 1), torch.diagonal(lam, dim1=-2, dim2=-1), lam_eq_vec)

        v_hat, jac = _ref_monoid_step_v136(
            v0_eff,
            erase_logit[:, t],
            p_anc[:, t],
            mu,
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
            at,
            el,
        )

        v_prev = torch.where(val_t.view(b, 1), v_hat.to(dtype=dt), v_prev)
        jac_prev = torch.where(val_t.view(b, 1, 1), jac.to(dtype=dt), jac_prev)
        started = started | val_t

        v_hats.append(torch.where(val_t.view(b, 1), v_hat.to(dtype=dt), v_seq[:, t].to(dtype=dt)))
        mu_reads.append(mu_read_t)
        lam_diag_reads.append(lam_diag_t)
        v_kvs.append(torch.where(val_t.view(b, 1), v_kv_t, vt))
        a_t_list.append(torch.where(val_t, at, zero_b))
        r_writes.append(torch.where(val_t.view(b, 1), r_s, zero_slots))
        p_reads.append(torch.where(val_t.view(b, 1), p_read, zero_slots))
        backpressures.append(torch.where(val_t, p_prev, zero_b))
        r_bars.append(torch.where(val_t, r_bar, zero_b))

    v_hat_seq = torch.stack(v_hats, dim=1).to(dtype=out_dt)
    mu_read_seq = torch.stack(mu_reads, dim=1).to(dtype=out_dt)
    lam_diag_read_seq = torch.stack(lam_diag_reads, dim=1).to(dtype=out_dt)
    v_kv_seq = torch.stack(v_kvs, dim=1).to(dtype=out_dt)
    a_t_seq = torch.stack(a_t_list, dim=1).to(dtype=out_dt)
    r_write_seq = torch.stack(r_writes, dim=1).to(dtype=out_dt)
    p_read_seq = torch.stack(p_reads, dim=1).to(dtype=out_dt)
    backpressure_seq = torch.stack(backpressures, dim=1).to(dtype=out_dt)
    r_bar_seq = torch.stack(r_bars, dim=1).to(dtype=out_dt)
    lam = 0.5 * (lam + lam.transpose(-1, -2))
    return (
        v_hat_seq,
        mu_read_seq,
        lam_diag_read_seq,
        v_kv_seq,
        phi_ptr.to(dtype=out_dt),
        occ.to(dtype=out_dt),
        k_mem.to(dtype=out_dt),
        v_mem.to(dtype=out_dt),
        el.to(dtype=out_dt),
        mu.to(dtype=out_dt),
        lam.to(dtype=out_dt),
        v_prev.to(dtype=out_dt),
        jac_prev.to(dtype=out_dt),
        started,
        a_t_seq,
        r_write_seq,
        p_read_seq,
        backpressure_seq,
        r_bar_seq,
    )


def eager_reference_v137_1(
    v_seq: torch.Tensor,
    v0_seq: torch.Tensor,
    erase_logit: torch.Tensor,
    aw: torch.Tensor,
    c_cb: torch.Tensor,
    pi_m: torch.Tensor,
    alpha: torch.Tensor,
    phi_mix: torch.Tensor,
    psi_mix: torch.Tensor,
    route_lie: torch.Tensor,
    z_patron: torch.Tensor,
    z_vip: torch.Tensor,
    z_turn: torch.Tensor,
    theta_C: torch.Tensor,
    theta_kappa: torch.Tensor,
    theta_vip: torch.Tensor,
    eta_vip: torch.Tensor,
    b_bar: torch.Tensor,
    b_open: torch.Tensor,
    k_t: torch.Tensor,
    q_t: torch.Tensor,
    v_t: torch.Tensor,
    z_slot: torch.Tensor,
    z_read: torch.Tensor,
    theta_rho: torch.Tensor,
    kappa_ptr: torch.Tensor,
    gamma_t: torch.Tensor,
    u_slot: torch.Tensor,
    W_kv2lie: torch.Tensor,
    K_mem_0: torch.Tensor,
    V_mem_0: torch.Tensor,
    valid_blk: torch.Tensor,
    torus_theta: torch.Tensor,
    g_roots: torch.Tensor,
    w_xattn_q: torch.Tensor,
    w_xattn_k: torch.Tensor,
    w_xattn_v: torch.Tensor,
    gamma_attn: torch.Tensor,
    theta_q: torch.Tensor,
    anchor_bank: torch.Tensor,
    P_km: torch.Tensor,
    phi_mat: torch.Tensor,
    psi_mat: torch.Tensor,
    phi_0: torch.Tensor | None = None,
    occ_0: torch.Tensor | None = None,
    a_raw_override: torch.Tensor | None = None,
    init_state: tuple[torch.Tensor, ...] | None = None,
    gamma_prior: float = 0.3,
    lambda_eq: float = 0.30,
    damping: float = 0.02,
    temp_r: float = 1.0,
    ckpt_stride: int = 16,
    K_anchor: torch.Tensor | None = None,
    rho_persist: float = 1.0,
) -> tuple[torch.Tensor, ...]:
    """Pure-PyTorch FP64-internal reference matching PersistentCabinetV137_1Autograd (4D mixture + stationary banks)."""
    del ckpt_stride
    assert 0.0 < float(rho_persist) <= 1.0, f"rho_persist must be in (0, 1], got {rho_persist}"
    if init_state is not None:
        if len(init_state) == 8:
            if phi_0 is None:
                phi_0 = init_state[0]
            if occ_0 is None:
                occ_0 = init_state[1]
            init_state = init_state[2:]
        elif len(init_state) == 5:
            if phi_0 is None:
                phi_0 = init_state[0]
            if occ_0 is None:
                occ_0 = init_state[1]
            init_state = init_state[2:]
        if init_state[2].dim() >= 1 and init_state[2].shape[-1] == _SPD8_UTRI_DIM:
            init_state = (init_state[0], init_state[1], unpack_spd8_upper(init_state[2]), *init_state[3:])

    unheaded = v_seq.dim() == 3
    if unheaded:
        b, t_len, _ = v_seq.shape
        h_cab = 1
        v_seq_h = v_seq.unsqueeze(1)
        v0_seq_h = v0_seq.unsqueeze(1)
        el_h = erase_logit.unsqueeze(1)
        aw_h = aw.unsqueeze(1)
        ccb_h = c_cb.unsqueeze(1)
        pim_h = pi_m.unsqueeze(1)
        alpha_h = alpha.unsqueeze(1)
        phimix_h = phi_mix.unsqueeze(1)
        psimix_h = psi_mix.unsqueeze(1)
        rt_h = route_lie.unsqueeze(1)
        zp_h = z_patron.reshape(b, 1, t_len)
        zv_h = z_vip.reshape(b, 1, t_len)
        zt_h = z_turn.reshape(b, 1, t_len)
        tc_h = theta_C.reshape(1)
        tk_h = theta_kappa.reshape(1)
        tv_h = theta_vip.reshape(1)
        ev_h = eta_vip.reshape(1)
        bb_h = b_bar.reshape(1)
        bo_h = b_open.reshape(1)
        kt_h = k_t.unsqueeze(1)
        qt_h = q_t.unsqueeze(1)
        vt_h = v_t.unsqueeze(1)
        zs_h = z_slot.unsqueeze(0) if z_slot.dim() == 1 else z_slot.unsqueeze(1)
        zr_h = z_read.unsqueeze(0) if z_read.dim() == 1 else z_read.unsqueeze(1)
        trho_h = theta_rho.reshape(1)
        kap_h = kappa_ptr.reshape(1)
        gam_t_h = (
            gamma_t.reshape(1)
            if gamma_t.dim() == 0 or (gamma_t.dim() == 1 and gamma_t.shape[0] == 1)
            else gamma_t.reshape(b, 1, t_len)
        )
        us_h = u_slot.unsqueeze(0) if u_slot.dim() == 1 else u_slot.unsqueeze(1)
        wkv2lie_h = W_kv2lie.unsqueeze(0)
        km0_h = K_mem_0.unsqueeze(0) if K_mem_0.dim() == 2 else K_mem_0.unsqueeze(1)
        ka0_h = None if K_anchor is None else (K_anchor.unsqueeze(0) if K_anchor.dim() == 2 else K_anchor.unsqueeze(1))
        vm0_h = V_mem_0.unsqueeze(0) if V_mem_0.dim() == 2 else V_mem_0.unsqueeze(1)
        if phi_0 is None:
            phi0_h = None
        elif phi_0.dim() == 0:
            phi0_h = phi_0.reshape(1)
        else:
            phi0_h = phi_0.reshape(b, 1)
        if occ_0 is None:
            occ0_h = None
        elif occ_0.dim() == 1:
            occ0_h = occ_0.unsqueeze(0)
        else:
            occ0_h = occ_0.unsqueeze(1)
        araw_h = None if a_raw_override is None else a_raw_override.reshape(b, 1, t_len)
        tor_h = torus_theta.unsqueeze(0)
        gr_h = g_roots.unsqueeze(0)
        wq_h = w_xattn_q.unsqueeze(0)
        wk_h = w_xattn_k.unsqueeze(0)
        wv_h = w_xattn_v.unsqueeze(0)
        gam_h = gamma_attn.reshape(1)
        tq_h = theta_q.unsqueeze(0)
        anc_h = anchor_bank.unsqueeze(0)
        pkm_h = P_km.unsqueeze(0)
        phimat_h = phi_mat.unsqueeze(0)
        psimat_h = psi_mat.unsqueeze(0)
        init_h = tuple(x.unsqueeze(1) for x in init_state) if init_state is not None else None
    else:
        b, h_cab, t_len, _ = v_seq.shape
        v_seq_h, v0_seq_h, el_h = v_seq, v0_seq, erase_logit
        aw_h, ccb_h, pim_h, alpha_h, phimix_h, psimix_h, rt_h = aw, c_cb, pi_m, alpha, phi_mix, psi_mix, route_lie
        zp_h = z_patron.reshape(b, h_cab, t_len)
        zv_h = z_vip.reshape(b, h_cab, t_len)
        zt_h = z_turn.reshape(b, h_cab, t_len)
        tc_h = theta_C.reshape(h_cab)
        tk_h = theta_kappa.reshape(h_cab)
        tv_h = theta_vip.reshape(h_cab)
        ev_h = eta_vip.reshape(h_cab)
        bb_h = b_bar.reshape(h_cab)
        bo_h = b_open.reshape(h_cab)
        kt_h, qt_h, vt_h, zs_h, zr_h, us_h = k_t, q_t, v_t, z_slot, z_read, u_slot
        trho_h = theta_rho.reshape(h_cab)
        kap_h = kappa_ptr.reshape(h_cab)
        gam_t_h = gamma_t.reshape(h_cab) if gamma_t.dim() == 1 else gamma_t.reshape(b, h_cab, t_len)
        wkv2lie_h = W_kv2lie
        km0_h, vm0_h = K_mem_0, V_mem_0
        ka0_h = K_anchor
        phi0_h = phi_0
        occ0_h = occ_0
        araw_h = None if a_raw_override is None else a_raw_override.reshape(b, h_cab, t_len)
        tor_h, gr_h, wq_h, wk_h, wv_h = torus_theta, g_roots, w_xattn_q, w_xattn_k, w_xattn_v
        gam_h = gamma_attn.reshape(h_cab)
        tq_h = theta_q
        anc_h, pkm_h, phimat_h, psimat_h = anchor_bank, P_km, phi_mat, psi_mat
        init_h = init_state

    # Materialize per-step contractions in FP64 so eager_reference_v137_1 is pure-FP64 end-to-end
    dt64 = torch.float64
    pa_h = torch.einsum("bhtr,hrkd->bhtkd", aw_h.to(dtype=dt64), anc_h.to(dtype=dt64))
    pcb_h = torch.einsum("bhtm,hmkd->bhtkd", pim_h.to(dtype=dt64), pkm_h.to(dtype=dt64))
    phi_h = torch.diag_embed(alpha_h.to(dtype=dt64)) + torch.einsum(
        "bhtr,hrkl->bhtkl", phimix_h.to(dtype=dt64), phimat_h.to(dtype=dt64)
    )
    psi_h = torch.einsum("bhtr,hrkl->bhtkl", psimix_h.to(dtype=dt64), psimat_h.to(dtype=dt64))

    per_head_outs = []
    for h in range(h_cab):
        init_cur = tuple(x[:, h] for x in init_h) if init_h is not None else None
        zs_c = zs_h[h] if zs_h.dim() == 2 else zs_h[:, h]
        zr_c = zr_h[h] if zr_h.dim() == 2 else zr_h[:, h]
        gamt_c = gam_t_h[h] if gam_t_h.dim() == 1 else gam_t_h[:, h]
        us_c = us_h[h] if us_h.dim() == 2 else us_h[:, h]
        km0_c = km0_h[h] if km0_h.dim() == 3 else km0_h[:, h]
        ka0_c = None if ka0_h is None else (ka0_h[h] if ka0_h.dim() == 3 else ka0_h[:, h])
        vm0_c = vm0_h[h] if vm0_h.dim() == 3 else vm0_h[:, h]
        phi0_c = None if phi0_h is None else (phi0_h[h] if phi0_h.dim() == 1 else phi0_h[:, h])
        occ0_c = None if occ0_h is None else (occ0_h[h] if occ0_h.dim() == 2 else occ0_h[:, h])
        araw_c = None if araw_h is None else araw_h[:, h]
        out_h = _reference_cabinet_v136_head(
            v_seq_h[:, h],
            v0_seq_h[:, h],
            el_h[:, h],
            pa_h[:, h],
            ccb_h[:, h],
            pcb_h[:, h],
            phi_h[:, h],
            psi_h[:, h],
            rt_h[:, h],
            zp_h[:, h],
            zv_h[:, h],
            zt_h[:, h],
            tc_h[h],
            tk_h[h],
            tv_h[h],
            ev_h[h],
            bb_h[h],
            bo_h[h],
            kt_h[:, h],
            qt_h[:, h],
            vt_h[:, h],
            zs_c,
            zr_c,
            trho_h[h],
            kap_h[h],
            gamt_c,
            us_c,
            wkv2lie_h[h],
            km0_c,
            vm0_c,
            phi0_c,
            occ0_c,
            araw_c,
            valid_blk,
            tor_h[h],
            gr_h[h],
            wq_h[h],
            wk_h[h],
            wv_h[h],
            gam_h[h],
            tq_h[h],
            init_state=init_cur,
            gamma_prior=gamma_prior,
            lambda_eq=lambda_eq,
            damping=damping,
            temp_r=temp_r,
            k_anchor_0=ka0_c,
            rho_persist=rho_persist,
        )
        per_head_outs.append(out_h)

    stacked = tuple(torch.stack([per_head_outs[h][idx] for h in range(h_cab)], dim=1) for idx in range(19))
    if unheaded:
        return tuple(x.squeeze(1) for x in stacked)
    return stacked


reference_cabinet_v137_1_rollout = eager_reference_v137_1


# ==============================================================================
# Single Fused 8-Warp CUDA Kernel (True +1 Headcount + Bar Sink KV -> W_kv2lie -> J2)
# ==============================================================================

_CUDA_V137_1_SRC = r"""
#define D_STATE 32
#define K_STAGES 8
#define MAX_R_OPS 10
#define K_CAB 8
#define D_KEY 16
#define D_VAL 32
#define XATTN_D 16
#define SYM8 36
#define PI_OVER_4 0.7853981633974483f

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

__device__ __forceinline__ double warp_sum32_d(double val) {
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

__device__ __forceinline__ void softmax8_inplace(const float* in, float* out) {
    float mx = in[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        mx = (in[i] > mx) ? in[i] : mx;
    }
    float esum = 0.0f;
    float e[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        e[i] = expf(in[i] - mx);
        esum += e[i];
    }
    float inv = 1.0f / esum;
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = e[i] * inv;
}

__device__ __forceinline__ void softmax9_inplace(
    const float* in8,
    float in_bar,
    float* out8,
    float& out_bar
) {
    float mx = in_bar;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        mx = (in8[i] > mx) ? in8[i] : mx;
    }
    float e_bar = expf(in_bar - mx);
    float esum = e_bar;
    float e[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        e[i] = expf(in8[i] - mx);
        esum += e[i];
    }
    float inv = 1.0f / esum;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out8[i] = e[i] * inv;
    }
    out_bar = e_bar * inv;
}

__device__ __forceinline__ float warp_softmax8_val(const float* logits, int warp, int lane) {
    float x = (lane < 8) ? logits[lane] : -1e30f;
    float mx = x;
    float m1 = __shfl_xor_sync(0xffffffffu, mx, 4); mx = (m1 > mx) ? m1 : mx;
    float m2 = __shfl_xor_sync(0xffffffffu, mx, 2); mx = (m2 > mx) ? m2 : mx;
    float m3 = __shfl_xor_sync(0xffffffffu, mx, 1); mx = (m3 > mx) ? m3 : mx;
    float ex = (lane < 8) ? expf(x - mx) : 0.0f;
    float esum = ex;
    esum += __shfl_xor_sync(0xffffffffu, esum, 4);
    esum += __shfl_xor_sync(0xffffffffu, esum, 2);
    esum += __shfl_xor_sync(0xffffffffu, esum, 1);
    float p = ex / esum;
    return __shfl_sync(0xffffffffu, p, warp);
}

__device__ __forceinline__ void warp_softmax9_val(
    const float* logits8,
    float logit_bar,
    int warp,
    int lane,
    float& r_s_out,
    float& r_bar_out
) {
    float x = (lane < 8) ? logits8[lane] : logit_bar;
    float mx = x;
    float m16 = __shfl_xor_sync(0xffffffffu, mx, 16); mx = (m16 > mx) ? m16 : mx;
    float m8  = __shfl_xor_sync(0xffffffffu, mx, 8);  mx = (m8  > mx) ? m8  : mx;
    float m4  = __shfl_xor_sync(0xffffffffu, mx, 4);  mx = (m4  > mx) ? m4  : mx;
    float m2  = __shfl_xor_sync(0xffffffffu, mx, 2);  mx = (m2  > mx) ? m2  : mx;
    float m1  = __shfl_xor_sync(0xffffffffu, mx, 1);  mx = (m1  > mx) ? m1  : mx;
    float ex = (lane < 9) ? expf(x - mx) : 0.0f;
    float esum = warp_sum32(ex);
    float p = ex / esum;
    r_s_out = __shfl_sync(0xffffffffu, p, warp);
    r_bar_out = __shfl_sync(0xffffffffu, p, 8);
}

// ------------------------------------------------------------------------------
// 8x8 Cholesky (FP64 internal), Solve, and Activity-Gated Congruent Decay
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

__device__ __forceinline__ void warp_congruent_a_fwd(
    const float lam_in[36],
    const float* theta_q,
    float a_t,
    float lambda_eq,
    float lam_out[8][8],
    int lane
) {
    double deff_self = 0.0;
    if (lane < 8) {
        double tq = (double)theta_q[lane];
        double d_q = 0.5 * (1.0 + tq * rsqrt(1.0 + tq * tq));
        deff_self = 1.0 - (double)a_t * (1.0 - d_q);
    }
    double deff_arr[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) deff_arr[j] = __shfl_sync(0xffffffffu, deff_self, j);
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            double l_sym = (double)lam_in[sym_idx(lane, j)];
            double v = deff_self * l_sym * deff_arr[j];
            if (lane == j) v += (1.0 - deff_self * deff_self) * (double)lambda_eq;
            lam_out[lane][j] = (float)v;
        }
    }
    __syncwarp(0xffffffffu);
}

__device__ __forceinline__ void warp_congruent_a_bwd(
    const float lam_in[36],
    const float d_lam_out[8][8],
    const float* __restrict__ theta_q,
    float a_t,
    float lambda_eq,
    float d_lam_in[8][8],
    float* __restrict__ d_theta_q,
    float& d_a_t,
    int lane
) {
    double tq = (lane < 8) ? (double)__ldg(&theta_q[lane]) : 0.0;
    double r_inv = (lane < 8) ? rsqrt(1.0 + tq * tq) : 0.0;
    double d_q = (lane < 8) ? (0.5 * (1.0 + tq * r_inv)) : 0.0;
    double deff_self = (lane < 8) ? (1.0 - (double)a_t * (1.0 - d_q)) : 0.0;
    double deff_arr[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) deff_arr[j] = __shfl_sync(0xffffffffu, deff_self, j);
    double g_deff = 0.0;
    if (lane < 8) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            double g_sym = 0.5 * ((double)d_lam_out[lane][j] + (double)d_lam_out[j][lane]);
            double l_sym = (double)lam_in[sym_idx(lane, j)];
            d_lam_in[lane][j] = (float)(deff_self * deff_arr[j] * g_sym);
            g_deff += 2.0 * g_sym * l_sym * deff_arr[j];
        }
        g_deff -= 2.0 * deff_self * (double)lambda_eq * (double)d_lam_out[lane][lane];
        d_theta_q[lane] += (float)(g_deff * (double)a_t * (0.5 * r_inv * r_inv * r_inv));
    }
    float da_part = (lane < 8) ? (float)(g_deff * (d_q - 1.0)) : 0.0f;
    float da_sum = warp_sum32(da_part);
    if (lane == 0) d_a_t += da_sum;
    __syncwarp(0xffffffffu);
}

// ------------------------------------------------------------------------------
// Mid-Trunk Cross-Attention over el[8][8]: 8-Warp Forward + Warp-0 Backward
// ------------------------------------------------------------------------------

__device__ __forceinline__ void xattn_fwd_8warp(
    float x_sh[9][32],
    const float el_slots[8][8],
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
    float* q_vec = x_scr + 384;
    float* kbar = x_scr + 400;
    float* attn_w = x_scr + 416;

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
            for (int l = 0; l < 8; ++l) acc = fmaf(w_k[d * 8 + l], el_slots[j][l], acc);
            k_proj[j][d] = acc;
        }
    }
    {
        int j = warp;
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc = fmaf(w_v[lane * 8 + l], el_slots[j][l], acc);
        v_proj[j][lane] = acc;
    }
    __syncthreads();

    if (warp == 0) {
        if (lane == 0) {
            float sc[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < 16; ++d) dot = fmaf(q_vec[d], k_proj[j][d], dot);
                sc[j] = dot * 0.25f;
            }
            softmax8_inplace(sc, attn_w);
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

__device__ __forceinline__ void warp_xattn_fwd_warp0(
    float x_sh[9][32],
    const float el_slots[8][8],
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
            for (int l = 0; l < 8; ++l) acc = fmaf(__ldg(&w_k[d * 8 + l]), el_slots[j][l], acc);
            k_proj[j][d] = acc;
        }
    }
    for (int idx = lane; idx < 8 * 32; idx += 32) {
        int j = idx >> 5;
        int d = idx & 31;
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc = fmaf(__ldg(&w_v[d * 8 + l]), el_slots[j][l], acc);
        v_proj[j][d] = acc;
    }
    __syncwarp(0xffffffffu);

    if (lane == 0) {
        float sc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) dot = fmaf(q_vec[d], k_proj[j][d], dot);
            sc[j] = dot * 0.25f;
        }
        softmax8_inplace(sc, attn_w);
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
    const float el_slots[8][8],
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    float gamma_attn,
    float d_el_slots[8][8],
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
            for (int l = 0; l < 8; ++l) acc = fmaf(__ldg(&w_k[d * 8 + l]), el_slots[j][l], acc);
            k_proj[j][d] = acc;
            d_k[j][d] = 0.0f;
        }
    }
    for (int idx = lane; idx < 8 * 32; idx += 32) {
        int j = idx >> 5;
        int d = idx & 31;
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) acc = fmaf(__ldg(&w_v[d * 8 + l]), el_slots[j][l], acc);
        v_proj[j][d] = acc;
        d_v[j][d] = 0.0f;
    }
    __syncwarp(0xffffffffu);

    if (lane == 0) {
        float sc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) dot = fmaf(q_vec[d], k_proj[j][d], dot);
            sc[j] = dot * 0.25f;
        }
        softmax8_inplace(sc, attn_w);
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
            d_el_slots[j][l] += g;
        }
    }
    for (int idx = lane; idx < 16 * 8; idx += 32) {
        int p = idx >> 3, l = idx & 7;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(d_k[j][p], el_slots[j][l], acc);
        d_w_k[idx] += acc;
    }
    for (int idx = lane; idx < 32 * 8; idx += 32) {
        int d = idx >> 3, l = idx & 7;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(d_v[j][d], el_slots[j][l], acc);
        d_w_v[idx] += acc;
    }
    __syncwarp(0xffffffffu);
}

// ------------------------------------------------------------------------------
// J2 8-Stage Affine Monoid + U1 Sinks (a_t-scaled): 8-Warp Fwd & Warp-0 Fwd/Bwd
// ------------------------------------------------------------------------------

__device__ __forceinline__ void monoid_stage_eval_params_v133(
    int k,
    const float m_vec[8],
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    float a_t,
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
        float phkl = phi[k * 8 + l];
        float pskl = psi[k * 8 + l];
        ph_dot = fmaf(phkl, ml, ph_dot);
        ps_dot = fmaf(pskl, ml, ps_dot);
        dtheta[l] = a_t * phkl;
    }
    thk = a_t * ph_dot;
    sig_e = dev_sigmoid(__ldg(&erase_logit[k]) + ps_dot);
    ek = a_t * sig_e;

    float pak = p_anc[k * D_STATE + lane];
    float th = tanhf(mk);
    float dth = 1.0f - th * th;
    float half_a = 0.5f * a_t;

    float ccb = __ldg(&c_cb[k]);
    float pcb = p_cb[k * D_STATE + lane];
    p_eff = pak + (half_a * th) * pcb;
    dp = (half_a * dth) * pcb;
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
        float pskl = psi[k * 8 + l];
        drho[l] = deg * pskl * gate_base + ((l == k) ? (ek * dgate) : 0.0f);
    }
}

__device__ __forceinline__ void monoid_stage_eval_params_v133_warp(
    int k,
    const float m_vec[8],
    const float* __restrict__ erase_logit,
    const float* __restrict__ p_anc,
    const float* __restrict__ c_cb,
    const float* __restrict__ p_cb,
    const float* __restrict__ phi,
    const float* __restrict__ psi,
    float a_t,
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
        ph_dot = fmaf(phi[k * 8 + l], ml, ph_dot);
        ps_dot = fmaf(psi[k * 8 + l], ml, ps_dot);
    }
    thk = a_t * ph_dot;
    dtheta_w = a_t * phi[k * 8 + warp];
    float sig_e = dev_sigmoid(__ldg(&erase_logit[k]) + ps_dot);
    float ek = a_t * sig_e;

    float pak = p_anc[k * D_STATE + lane];
    float th = tanhf(mk);
    float dth = 1.0f - th * th;
    float half_a = 0.5f * a_t;

    float ccb = __ldg(&c_cb[k]);
    float pcb = p_cb[k * D_STATE + lane];
    p_eff = pak + (half_a * th) * pcb;
    dp = (half_a * dth) * pcb;
    float dot_p_pcb = warp_sum32(p_eff * pcb);
    float d_dot = warp_sum32(pcb * dp) * 0.125f;
    float sig_c = dev_sigmoid(ccb + dot_p_pcb * 0.125f);
    float dsig = sig_c * (1.0f - sig_c) * d_dot;
    float gate_base = 0.25f * sig_c + 0.75f * (th * th);
    float dgate = 0.25f * dsig + 1.5f * th * dth;

    rho_k = ek * gate_base;
    c_k = 1.0f - rho_k;
    float deg = ek * (1.0f - sig_e);
    drho_w = deg * psi[k * 8 + warp] * gate_base + ((warp == k) ? (ek * dgate) : 0.0f);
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
    float a_t,
    const float* torus_theta,
    const float* root_z,
    const float* root_w,
    int z_stride,
    int tid
) {
    int warp = tid >> 5;
    int lane = tid & 31;
    float thk, dtheta_w, p_eff, dp, rho_k, c_k, drho_w;
    monoid_stage_eval_params_v133_warp(
        k, m_vec, erase_logit, p_anc, c_cb, p_cb, phi, psi, a_t, warp, lane,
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
    float a_t,
    const float* __restrict__ torus_theta,
    const float* __restrict__ root_z,
    const float* __restrict__ root_w,
    int lane
) {
    float thk, dtheta[8], sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho[8];
    monoid_stage_eval_params_v133(
        k, m_vec, erase_logit, p_anc, c_cb, p_cb, phi, psi, a_t, lane,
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

__device__ __forceinline__ void monoid_stage_bwd_one_v133(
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
    float a_t,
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
    float& d_a_t,
    float* __restrict__ d_torus_theta,
    float* __restrict__ d_B_schur,
    int lane
) {
    float thk, dtheta[8], sig_e, ek, p_eff, dp, sig_c, d_dot, gate_base, dgate, rho_k, c_k, drho[8];
    monoid_stage_eval_params_v133(
        k, m_vec, erase_logit, p_anc, c_cb, p_cb, phi, psi, a_t, lane,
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
        float da_l = 0.0f;
        if (lane < 8) {
            int l = lane;
            float phkl = phi[k * 8 + l];
            float ml = m_vec[l];
            float term = ml * d_thk + d_dtheta[l];
            d_phi[k * 8 + l] += a_t * term;
            d_m[l] += a_t * phkl * d_thk;
            da_l = phkl * term;
        }
        float da_s = warp_sum32(da_l);
        if (lane == 0) d_a_t += da_s;
        __syncwarp(0xffffffffu);
    }

    float d_ek = gate_base * d_rho_k + dgate * d_drho[k];
    float d_gb = ek * d_rho_k;
    float d_dgb = ek * d_drho[k];
    {
        float deg_ds = sig_e * (1.0f - sig_e);
        float s_de = 0.0f;
        #pragma unroll
        for (int l = 0; l < 8; ++l) s_de += psi[k * 8 + l] * d_drho[l];
        d_gb += a_t * deg_ds * s_de;
        float deg_ds2 = deg_ds * (1.0f - 2.0f * sig_e);
        float d_ze = a_t * deg_ds * d_ek + a_t * gate_base * deg_ds2 * s_de;
        if (lane == 0) {
            d_a_t += sig_e * d_ek + gate_base * deg_ds * s_de;
            d_erase_logit[k] += d_ze;
        }
        if (lane < 8) {
            int l = lane;
            float pskl = psi[k * 8 + l];
            d_psi[k * 8 + l] += d_ze * m_vec[l] + a_t * gate_base * deg_ds * d_drho[l];
            d_m[l] += d_ze * pskl;
        }
        __syncwarp(0xffffffffu);
    }

    float mk = m_vec[k];
    float th = tanhf(mk);
    float dth = 1.0f - th * th;
    float half_a = 0.5f * a_t;
    {
        float pcb = p_cb[k * D_STATE + lane];
        float sig_c_der = sig_c * (1.0f - sig_c);
        float sig_c_der2 = sig_c_der * (1.0f - 2.0f * sig_c);
        float d_sig_c = 0.25f * d_gb;
        float d_dsig_c = 0.25f * d_dgb;
        float d_sc = sig_c_der * d_sig_c + sig_c_der2 * d_dot * d_dsig_c;
        float d_ddot = sig_c_der * d_dsig_c;

        float d_peff_tot = d_peff + (0.125f * d_sc) * pcb;
        float d_dp_tot = d_dp + (0.125f * d_ddot) * pcb;
        d_p_anc[k * D_STATE + lane] += d_peff_tot;
        d_p_cb[k * D_STATE + lane] += (0.125f * d_sc) * p_eff + (0.125f * d_ddot) * dp + (half_a * th) * d_peff_tot + (half_a * dth) * d_dp_tot;
        float dot_pe_pcb = warp_sum32(d_peff_tot * pcb);
        float dot_dp_pcb = warp_sum32(d_dp_tot * pcb);
        if (lane == 0) {
            d_c_cb[k] += d_sc;
            float d_th = half_a * dot_pe_pcb + 1.5f * th * d_gb + 1.5f * dth * d_dgb;
            float d_dth = half_a * dot_dp_pcb + 1.5f * th * d_dgb;
            d_m[k] += dth * d_th - 2.0f * th * dth * d_dth;
            d_a_t += 0.5f * th * dot_pe_pcb + 0.5f * dth * dot_dp_pcb;
        }
    }
    __syncwarp(0xffffffffu);
}


// ------------------------------------------------------------------------------
// StateCkptV133 (796 floats = 3,184 B) & FwdSharedV133
// ------------------------------------------------------------------------------

struct alignas(16) StateCkptV133 {
    float el[8][8];         // 256 B (64 floats)
    float mu[8];            // 32 B  (8 floats)
    float lam[36];          // 144 B (36 floats)
    float k_mem[8][16];     // 512 B (128 floats)
    float v_mem[8][32];     // 1024 B (256 floats)
    float occ[8];           // 32 B  (8 floats)
    float phi;              // 4 B   (1 float)
    float pad_snap[3];      // 12 B  (3 floats) -> 2,016 B (504 floats)
    float v_prev[32];       // 128 B (32 floats)
    float jac_prev[32][8];  // 1024 B (256 floats)
    int started;            // 4 B
    int pad[3];             // 12 B -> 3,184 B (796 floats)
};

struct alignas(16) FwdSharedV137_1 {
    StateCkptV133 cur;
    float lam_p[8][8];
    float lam_upd[8][8];
    float L[8][8];
    float P[8][8];
    float tmp[8][8];
    float delta[8];
    float rhs[8];
    float r_t[8];
    float occ_s8[8];
    float kv_s8_a[8];
    alignas(16) float stage_x[9][32];
    float Z[4][32][33];
    float torus[64];
    float rw[64];
    float wq[512];
    float wk[128];
    float wv[256];
    float tq[8];
    float s_phi_mat[MAX_R_OPS * 64];
    float s_psi_mat[MAX_R_OPS * 64];
    float s_phi_t[64];
    float s_psi_t[64];
    float s_p_anc[8][32];
    float s_p_cb[8][32];
    float s_aw[MAX_R_OPS];
    float s_pi_m[4];
    float s_alpha[8];
    float s_phi_mix[MAX_R_OPS];
    float s_psi_mix[MAX_R_OPS];
    float s_pad_mix[2];
    alignas(16) union {
        struct {
            float scr_ry[9][32];
            float scr_rv[32];
            float scr_tyv[32];
            float scr_uk[32];
        } p;
        float xattn_scr[424];
    } ws;
};

static_assert((sizeof(FwdSharedV137_1) % 16) == 0, "FwdSharedV137_1 must be 16B aligned");

__device__ __forceinline__ void eval_phase1_v133(
    int bt_idx,
    float a_t,
    float lambda_eq,
    float damping,
    const float* __restrict__ v_seq,
    const float* theta_q,
    const float lam_cur[36],
    const float v_prev[32],
    const float jac_prev[32][8],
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

    if (warp == 0) {
        warp_congruent_a_fwd(lam_cur, theta_q, a_t, lambda_eq, lam_p, lane);
    } else if (warp == 1 && lane < 8) {
        float s = 0.0f;
        #pragma unroll 8
        for (int d = 0; d < 32; ++d) s = fmaf(jac_prev[d][lane], v_seq[bt_idx * 32 + d] - v_prev[d], s);
        rhs[lane] = a_t * s;
    } else if (warp == 2 || warp == 3) {
        int idx = tid - 64;
        int r = idx >> 3, c = idx & 7;
        float s = 0.0f;
        #pragma unroll 8
        for (int d = 0; d < 32; ++d) s = fmaf(jac_prev[d][r], jac_prev[d][c], s);
        tmp_buf[r][c] = a_t * s;
    }
    __syncthreads();

    if (warp == 0) {
        if (lane < 8) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float sym = 0.5f * ((lam_p[lane][j] + tmp_buf[lane][j]) + (lam_p[j][lane] + tmp_buf[j][lane]));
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

__device__ __forceinline__ void save_ckpt_v133(
    const StateCkptV133& src,
    StateCkptV133* dst,
    float k_mem_reg,
    float v_mem_reg,
    float occ_reg,
    float phi_reg,
    int warp,
    int lane,
    int tid
) {
    const float* sp = reinterpret_cast<const float*>(&src);
    float* dp = reinterpret_cast<float*>(dst);
    if (tid < 108) dp[tid] = sp[tid];
    if (lane < 16) dst->k_mem[warp][lane] = k_mem_reg;
    dst->v_mem[warp][lane] = v_mem_reg;
    if (lane == 0) dst->occ[warp] = occ_reg;
    if (tid == 0) dst->phi = phi_reg;
    for (int idx = tid; idx < 292; idx += 256) dp[504 + idx] = sp[504 + idx];
}

__device__ __forceinline__ void load_ckpt_v133(
    const StateCkptV133* src,
    StateCkptV133& dst,
    int tid
) {
    const float* sp = reinterpret_cast<const float*>(src);
    float* dp = reinterpret_cast<float*>(&dst);
    int n_words = (int)(sizeof(StateCkptV133) / sizeof(float));
    for (int idx = tid; idx < n_words; idx += 256) dp[idx] = sp[idx];
}

extern "C" __global__ void cabinet_v137_1_fwd_kernel(
    int B, int H_cab, int T, int ckpt_stride, int num_chunks, int r_ops,
    int has_init_state, int save_ckpt_flag,
    int has_phi0, int phi0_per_batch,
    int has_occ0, int occ0_per_batch,
    int has_a_raw_override,
    int k0_per_batch, int v0_per_batch,
    int has_k_anchor, int ka_per_batch,
    int z_per_step, int z_read_per_step, int gamma_per_step, int u_per_step,
    float gamma_prior, float lambda_eq, float damping, float temp_r, float rho_persist,
    const float* __restrict__ v_seq,
    const float* __restrict__ v0_seq,
    const float* __restrict__ erase_logit,
    const float* __restrict__ aw,
    const float* __restrict__ c_cb,
    const float* __restrict__ pi_m,
    const float* __restrict__ alpha,
    const float* __restrict__ phi_mix,
    const float* __restrict__ psi_mix,
    const float* __restrict__ route_lie,
    const float* __restrict__ z_patron,
    const float* __restrict__ z_vip,
    const float* __restrict__ z_turn,
    const float* __restrict__ theta_C,
    const float* __restrict__ theta_kappa,
    const float* __restrict__ theta_vip,
    const float* __restrict__ eta_vip,
    const float* __restrict__ b_bar,
    const float* __restrict__ b_open,
    const float* __restrict__ a_raw_override,
    const float* __restrict__ k_t_arr,
    const float* __restrict__ q_t_arr,
    const float* __restrict__ v_t_arr,
    const float* __restrict__ z_slot,
    const float* __restrict__ z_read,
    const float* __restrict__ theta_rho,
    const float* __restrict__ kappa_ptr,
    const float* __restrict__ gamma_t_arr,
    const float* __restrict__ u_slot,
    const float* __restrict__ W_kv2lie,
    const float* __restrict__ K_mem_0,
    const float* __restrict__ V_mem_0,
    const float* __restrict__ K_anchor,
    const float* __restrict__ phi_0,
    const float* __restrict__ occ_0,
    const unsigned char* __restrict__ valid_blk,
    const float* __restrict__ torus_theta,
    const float* __restrict__ root_z,
    const float* __restrict__ root_w,
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    const float* __restrict__ gamma_attn_arr,
    const float* __restrict__ theta_q,
    const float* __restrict__ anchor_bank,
    const float* __restrict__ P_km,
    const float* __restrict__ phi_mat,
    const float* __restrict__ psi_mat,
    const float* __restrict__ el_0,
    const float* __restrict__ mu_0,
    const float* __restrict__ lam_0,
    const float* __restrict__ v_prev_0,
    const float* __restrict__ jac_prev_0,
    const unsigned char* __restrict__ started_0,
    float* __restrict__ v_hat_seq,
    float* __restrict__ mu_read_seq,
    float* __restrict__ lam_diag_read_seq,
    float* __restrict__ v_kv_seq,
    float* __restrict__ phi_T,
    float* __restrict__ occ_T,
    float* __restrict__ K_mem_T,
    float* __restrict__ V_mem_T,
    float* __restrict__ el_T,
    float* __restrict__ mu_T,
    float* __restrict__ lam_T,
    float* __restrict__ v_prev_T,
    float* __restrict__ jac_prev_T,
    unsigned char* __restrict__ started_T,
    float* __restrict__ a_t_seq,
    float* __restrict__ r_write_seq,
    float* __restrict__ p_read_seq,
    float* __restrict__ backpressure_seq,
    float* __restrict__ r_bar_seq,
    StateCkptV133* __restrict__ ckpt_buf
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
    const float* W_kv2lie_h = W_kv2lie + h * 1024;
    float gamma_attn_h = gamma_attn_arr[h];
    const float* theta_q_h = theta_q + h * 8;
    const float* anchor_bank_h = anchor_bank + h * (r_ops * 256);
    const float* P_km_h = P_km + h * 1024;
    const float* phi_mat_h = phi_mat + h * (r_ops * 64);
    const float* psi_mat_h = psi_mat + h * (r_ops * 64);
    float rho_h = dev_sigmoid(theta_rho[h]);
    float kappa_ptr_h = kappa_ptr[h];
    float C_h = 8.0f * dev_sigmoid(theta_C[h]);
    float kappa_m_h = log1pf(expf(theta_kappa[h]));
    float gamma_vip_h = log1pf(expf(theta_vip[h]));
    float eta_vip_h = eta_vip[h];
    float b_bar_h = b_bar[h];
    float b_open_h = b_open[h];
    float f_p = rho_persist;
    float fp2 = f_p * f_p;
    float alpha_p = 1.0f - f_p;
    float one_m_fp2 = 1.0f - fp2;

    __shared__ FwdSharedV137_1 S;

    for (int idx = tid; idx < 4096; idx += 256) {
        int jr = idx >> 10;
        int rem = idx & 1023;
        S.Z[jr][rem >> 5][rem & 31] = root_z_h[idx];
    }
    if (tid < 64) {
        S.torus[tid] = torus_h[tid];
        S.rw[tid] = root_w_h[tid];
    }
    for (int idx = tid; idx < 512; idx += 256) {
        S.wq[idx] = w_q_h[idx];
    }
    int mat_elems = r_ops * 64;
    for (int idx = tid; idx < mat_elems; idx += 256) {
        S.s_phi_mat[idx] = phi_mat_h[idx];
        S.s_psi_mat[idx] = psi_mat_h[idx];
    }
    if (tid < 128) S.wk[tid] = w_k_h[tid];
    S.wv[tid] = w_v_h[tid];
    if (tid < 8) S.tq[tid] = theta_q_h[tid];

    float anc_reg[MAX_R_OPS];
    #pragma unroll
    for (int r = 0; r < MAX_R_OPS; ++r) {
        anc_reg[r] = (r < r_ops) ? anchor_bank_h[r * 256 + tid] : 0.0f;
    }
    float pkm_reg[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        pkm_reg[m] = P_km_h[m * 256 + tid];
    }

    float k_mem_reg = 0.0f;
    float k_anchor_reg = 0.0f;
    if (lane < 16) {
        int k_off = k0_per_batch ? (bh * 128 + warp * 16 + lane) : (h * 128 + warp * 16 + lane);
        k_mem_reg = K_mem_0[k_off];
        if (has_k_anchor) {
            int ka_off = ka_per_batch ? (bh * 128 + warp * 16 + lane) : (h * 128 + warp * 16 + lane);
            k_anchor_reg = K_anchor[ka_off];
        } else {
            k_anchor_reg = k_mem_reg;
        }
    }
    int v_off = v0_per_batch ? (bh * 256 + warp * 32 + lane) : (h * 256 + warp * 32 + lane);
    float v_mem_reg = V_mem_0[v_off];
    float phi_reg = 0.0f;
    if (has_phi0) {
        phi_reg = phi0_per_batch ? phi_0[bh] : phi_0[h];
    }
    float occ_reg = 0.0f;
    if (has_occ0) {
        int o_off = occ0_per_batch ? (bh * 8 + warp) : (h * 8 + warp);
        occ_reg = occ_0[o_off];
    }

    if (!has_init_state) {
        if (tid < 64) S.cur.el[tid >> 3][tid & 7] = 0.0f;
        if (tid < 8) S.cur.mu[tid] = 0.0f;
        if (tid < 36) {
            int r, c;
            sym_rc(tid, r, c);
            S.cur.lam[tid] = (r == c) ? gamma_prior : 0.0f;
        }
        if (tid < 32) S.cur.v_prev[tid] = 0.0f;
        S.cur.jac_prev[tid >> 3][tid & 7] = 0.0f;
        if (tid == 0) S.cur.started = 0;
    } else {
        if (tid < 64) S.cur.el[tid >> 3][tid & 7] = el_0[bh * 64 + tid];
        if (tid < 8) S.cur.mu[tid] = mu_0[bh * 8 + tid];
        if (tid < 36) {
            int r, c;
            sym_rc(tid, r, c);
            S.cur.lam[tid] = 0.5f * (lam_0[bh * 64 + r * 8 + c] + lam_0[bh * 64 + c * 8 + r]);
        }
        if (tid < 32) S.cur.v_prev[tid] = v_prev_0[bh * 32 + tid];
        S.cur.jac_prev[tid >> 3][tid & 7] = jac_prev_0[bh * 256 + tid];
        if (tid == 0) S.cur.started = (started_0[bh] != 0) ? 1 : 0;
    }
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        if (save_ckpt_flag) {
            if ((t % ckpt_stride) == 0) {
                save_ckpt_v133(S.cur, &ckpt_buf[bh * num_chunks + (t / ckpt_stride)], k_mem_reg, v_mem_reg, occ_reg, phi_reg, warp, lane, tid);
            }
            __syncthreads();
        }

        int bt_idx = bh * T + t;
        int val = (valid_blk[b * T + t] != 0) ? 1 : 0;
        if (!val) {
            if (tid < 32) {
                v_hat_seq[bt_idx * 32 + tid] = v_seq[bt_idx * 32 + tid];
                v_kv_seq[bt_idx * 32 + tid] = v_t_arr[bt_idx * 32 + tid];
            }
            if (tid < 8) {
                mu_read_seq[bt_idx * 8 + tid] = 0.0f;
                lam_diag_read_seq[bt_idx * 8 + tid] = lambda_eq;
                r_write_seq[bt_idx * 8 + tid] = 0.0f;
                p_read_seq[bt_idx * 8 + tid] = 0.0f;
            }
            if (tid == 0) {
                a_t_seq[bt_idx] = 0.0f;
                backpressure_seq[bt_idx] = 0.0f;
                r_bar_seq[bt_idx] = 0.0f;
            }
            __syncthreads();
            continue;
        }

        // Top-of-valid-step rho_persist fade + K_anchor pullback (bit-exact identity at f_p == 1.0f)
        occ_reg = f_p * occ_reg;
        v_mem_reg = f_p * v_mem_reg;
        if (tid < 8) S.cur.mu[tid] = f_p * S.cur.mu[tid];
        if (tid < 64) S.cur.el[tid >> 3][tid & 7] = f_p * S.cur.el[tid >> 3][tid & 7];
        if (tid < 36) {
            int r, c;
            sym_rc(tid, r, c);
            S.cur.lam[tid] = fp2 * S.cur.lam[tid] + ((r == c) ? (one_m_fp2 * 0.35f) : 0.0f);
        }
        {
            float k_mix = (lane < 16) ? (f_p * k_mem_reg + alpha_p * k_anchor_reg) : 0.0f;
            float km_norm_sq = warp_sum32(k_mix * k_mix);
            float km_inv_r = rsqrtf(km_norm_sq + 1e-6f);
            float k_nrm = k_mix * km_inv_r;
            if (lane < 16) k_mem_reg = k_mem_reg + alpha_p * (k_nrm - k_mem_reg);
        }

        if (lane == 0) S.occ_s8[warp] = occ_reg;
        if (tid < 8) {
            S.s_alpha[tid] = __ldg(&alpha[bt_idx * 8 + tid]);
        }
        if (tid < r_ops) {
            S.s_aw[tid] = __ldg(&aw[bt_idx * r_ops + tid]);
            S.s_phi_mix[tid] = __ldg(&phi_mix[bt_idx * r_ops + tid]);
            S.s_psi_mix[tid] = __ldg(&psi_mix[bt_idx * r_ops + tid]);
        }
        if (tid < 4) {
            S.s_pi_m[tid] = __ldg(&pi_m[bt_idx * 4 + tid]);
        }
        __syncthreads();

        float O_prev = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) O_prev += S.occ_s8[j];
        float P_prev = kappa_m_h * log1pf(expf(O_prev - C_h));
        float a_raw = 0.0f;
        if (has_a_raw_override) {
            a_raw = __ldg(&a_raw_override[bt_idx]);
        } else {
            float u_a = __ldg(&z_patron[bt_idx]) + b_open_h - P_prev;
            float sig_ua = dev_sigmoid(u_a);
            a_raw = sig_ua * sig_ua;
        }
        float a_t = (1.05f * a_raw * a_raw) / (a_raw + 0.05f);
        if (tid == 0) {
            a_t_seq[bt_idx] = a_t;
            backpressure_seq[bt_idx] = P_prev;
        }

        // Part B FIRST: 9-Way Booth + Bar Softmax + True +1 Occupancy + Phase-pointer Cayley KV
        phi_reg = phi_reg + PI_OVER_4 * a_t * rho_h;
        float v_vip = dev_sigmoid(__ldg(&z_vip[bt_idx]));
        if (lane == 0) {
            float z_val = z_per_step ? __ldg(&z_slot[bt_idx * 8 + warp]) : __ldg(&z_slot[h * 8 + warp]);
            S.kv_s8_a[warp] = z_val + kappa_ptr_h * cosf(phi_reg - PI_OVER_4 * (float)warp)
                              + eta_vip_h * (2.0f * v_vip - 1.0f) - gamma_vip_h * occ_reg;
        }
        __syncthreads();

        {
            float r_s = 0.0f;
            float r_bar = 0.0f;
            warp_softmax9_val(S.kv_s8_a, b_bar_h, warp, lane, r_s, r_bar);
            if (lane == 0) r_write_seq[bt_idx * 8 + warp] = r_s;
            if (tid == 0) r_bar_seq[bt_idx] = r_bar;
            float g_kv_s = a_t * r_s;

            float delta_turn = 0.25f * dev_sigmoid(__ldg(&z_turn[bt_idx]));
            float turn_s = a_t * delta_turn * (1.0f - r_s) * (1.0f - 0.85f * occ_reg);
            float o_tilde_s = (1.0f - turn_s) * occ_reg;
            occ_reg = o_tilde_s + g_kv_s * (1.0f - o_tilde_s);

            float kt_raw = (lane < 16) ? __ldg(&k_t_arr[bt_idx * 16 + lane]) : 0.0f;
            float kt_mean = warp_sum32(kt_raw) * 0.0625f;
            float kt_val = (lane < 16) ? (kt_raw - kt_mean) : 0.0f;
            float k_norm_sq = warp_sum32(kt_val * kt_val);
            float k_unit = kt_val * rsqrtf(k_norm_sq + 1e-6f);
            float k_blend = (1.0f - g_kv_s) * k_mem_reg + g_kv_s * k_unit;
            float kb_norm_sq = warp_sum32(k_blend * k_blend);
            float kb_inv_norm = rsqrtf(kb_norm_sq + 1e-6f);
            float k_normed = k_blend * kb_inv_norm;
            float eta_k = (1.02f * g_kv_s) / (g_kv_s + 0.02f);
            k_mem_reg = k_mem_reg + eta_k * (k_normed - k_mem_reg);

            int p = lane >> 1;
            int is_odd = lane & 1;
            float gam_val = gamma_per_step ? __ldg(&gamma_t_arr[bt_idx]) : __ldg(&gamma_t_arr[h]);
            float u_val = u_per_step ? __ldg(&u_slot[bt_idx * 16 + p]) : __ldg(&u_slot[h * 16 + p]);
            float tau_p = 0.5f * (a_t * gam_val) * u_val;
            float inv = 1.0f / (1.0f + tau_p * tau_p);
            float ca = (1.0f - tau_p * tau_p) * inv;
            float sa = 2.0f * tau_p * inv;
            float vp_sh = __shfl_xor_sync(0xffffffffu, v_mem_reg, 1);
            float v_rot = is_odd ? (sa * vp_sh + ca * v_mem_reg) : (ca * v_mem_reg - sa * vp_sh);
            float vt_val = __ldg(&v_t_arr[bt_idx * 32 + lane]);
            v_mem_reg = (1.0f - g_kv_s) * v_rot + g_kv_s * vt_val;

            float qt_val = (lane < 16) ? __ldg(&q_t_arr[bt_idx * 16 + lane]) : 0.0f;
            float dot_q = warp_sum32(qt_val * k_mem_reg);
            if (lane == 0) {
                float zr_val = z_read_per_step ? __ldg(&z_read[bt_idx * 8 + warp]) : __ldg(&z_read[h * 8 + warp]);
                S.kv_s8_a[warp] = dot_q * temp_r + zr_val;
            }
        }
        __syncthreads();

        {
            float p_s = warp_softmax8_val(S.kv_s8_a, warp, lane);
            if (lane == 0) p_read_seq[bt_idx * 8 + warp] = p_s;
            S.ws.p.scr_ry[warp][lane] = p_s * v_mem_reg;
        }
        __syncthreads();

        // Serial Coupling: v_kv_t -> v0_eff = v0_seq + W_kv2lie @ v_kv_t
        {
            float vr = 0.0f;
            #pragma unroll
            for (int s = 0; s < 8; ++s) vr += S.ws.p.scr_ry[s][lane];
            if (warp == 0) v_kv_seq[bt_idx * 32 + lane] = vr;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = warp * 4 + i;
                float acc = warp_sum32(__ldg(&W_kv2lie_h[d * 32 + lane]) * vr);
                if (lane == 0) S.stage_x[0][d] = v0_seq[bt_idx * 32 + d] + acc;
            }
            if (warp >= 1) S.stage_x[warp][lane] = 0.0f;
            if (warp == 0) S.stage_x[8][lane] = 0.0f;
        }

        // Part A SECOND Phase 1: IEKF + Congruent Decay
        if (S.cur.started) {
            eval_phase1_v133(
                bt_idx, a_t, lambda_eq, damping,
                v_seq, S.tq, S.cur.lam, S.cur.v_prev, S.cur.jac_prev,
                S.lam_p, S.lam_upd, S.L, S.P, S.tmp, S.delta, S.rhs, tid
            );
            if (tid < 8) S.cur.mu[tid] += S.delta[tid];
            if (tid < 36) {
                int r, c;
                sym_rc(tid, r, c);
                S.cur.lam[tid] = S.lam_upd[r][c];
            }
            if (tid < 64) {
                int s = tid >> 3, k = tid & 7;
                S.cur.el[s][k] += __ldg(&route_lie[bt_idx * 8 + s]) * S.delta[k];
            }
        }
        {
            float pak = 0.0f;
            #pragma unroll
            for (int r = 0; r < MAX_R_OPS; ++r) {
                if (r < r_ops) pak = fmaf(S.s_aw[r], anc_reg[r], pak);
            }
            S.s_p_anc[warp][lane] = pak;

            float pcb = 0.0f;
            #pragma unroll
            for (int m = 0; m < 4; ++m) pcb = fmaf(S.s_pi_m[m], pkm_reg[m], pcb);
            S.s_p_cb[warp][lane] = pcb;

            if (tid < 64) {
                int k_idx = tid >> 3;
                int l_idx = tid & 7;
                float ph_v = 0.0f;
                float ps_v = 0.0f;
                #pragma unroll
                for (int r = 0; r < MAX_R_OPS; ++r) {
                    if (r < r_ops) {
                        int idx_rk = r * 64 + tid;
                        ph_v = fmaf(S.s_phi_mix[r], S.s_phi_mat[idx_rk], ph_v);
                        ps_v = fmaf(S.s_psi_mix[r], S.s_psi_mat[idx_rk], ps_v);
                    }
                }
                if (k_idx == l_idx) ph_v += S.s_alpha[k_idx];
                S.s_phi_t[tid] = ph_v;
                S.s_psi_t[tid] = ps_v;
            }
        }
        __syncthreads();

        if (tid < 8) {
            mu_read_seq[bt_idx * 8 + tid] = S.cur.mu[tid];
            lam_diag_read_seq[bt_idx * 8 + tid] = S.cur.lam[sym_idx(tid, tid)];
        }

        // Part A SECOND Phase 2: 8-Stage Affine Monoid + Midpoint XAttn (after k == 3)
        for (int k = 0; k < 8; ++k) {
            if (k == 4) {
                xattn_fwd_8warp(
                    S.stage_x, S.cur.el, S.wq, S.wk, S.wv, gamma_attn_h,
                    S.ws.xattn_scr, tid
                );
            }
            monoid_stage_fwd_one_8warp(
                k, S.stage_x, S.ws.p.scr_ry, S.ws.p.scr_rv, S.ws.p.scr_tyv, S.ws.p.scr_uk,
                S.cur.mu, erase_logit + bt_idx * 8, &S.s_p_anc[0][0],
                c_cb + bt_idx * 8, &S.s_p_cb[0][0],
                S.s_phi_t, S.s_psi_t, a_t,
                S.torus, &S.Z[0][0][0], S.rw, 33, tid
            );
        }

        if (tid < 32) {
            float vh = S.stage_x[0][tid];
            S.cur.v_prev[tid] = vh;
            v_hat_seq[bt_idx * 32 + tid] = vh;
        }
        S.cur.jac_prev[tid >> 3][tid & 7] = S.stage_x[1 + (tid & 7)][tid >> 3];
        if (tid == 0) S.cur.started = 1;
        __syncthreads();
    }

    if (tid == 0) phi_T[bh] = phi_reg;
    if (lane == 0) occ_T[bh * 8 + warp] = occ_reg;
    if (lane < 16) K_mem_T[bh * 128 + warp * 16 + lane] = k_mem_reg;
    V_mem_T[bh * 256 + warp * 32 + lane] = v_mem_reg;
    if (tid < 64) {
        int r = tid >> 3, c = tid & 7;
        el_T[bh * 64 + tid] = S.cur.el[r][c];
        lam_T[bh * 64 + tid] = S.cur.lam[sym_idx(r, c)];
    }
    if (tid < 8) mu_T[bh * 8 + tid] = S.cur.mu[tid];
    if (tid < 32) v_prev_T[bh * 32 + tid] = S.cur.v_prev[tid];
    jac_prev_T[bh * 256 + tid] = S.cur.jac_prev[tid >> 3][tid & 7];
    if (tid == 0) started_T[bh] = (S.cur.started != 0) ? 1 : 0;
}

// ------------------------------------------------------------------------------
// Backward Structures & Kernels (Static SMEM = 0 B, Dynamic SMEM <= 49,152 B at C=16)
// ------------------------------------------------------------------------------

struct alignas(16) StepTapeLightV133 {
    float v_prev_in[32];      // 128 B
    float jac_prev_in[32][8]; // 1024 B
    float delta[8];           // 32 B
    float lam_upd[36];        // 144 B
    int started_in;           // 4 B
    int cont;                 // 4 B
    int valid;                // 4 B
    int pad;                  // 4 B -> 1,344 B
};

struct alignas(16) LocalSnapV133 {
    float el[8][8];           // 256 B
    float mu[8];              // 32 B
    float lam[36];            // 144 B
    float k_mem[8][16];       // 512 B
    float v_mem[8][32];       // 1024 B
    float occ[8];             // 32 B
    float phi;                // 4 B
    float pad_snap[3];        // 12 B -> 2,016 B (exact prefix match to StateCkptV133!)
};

struct alignas(16) BwdFixedV137_1 {
    union {
        struct {
            StateCkptV133 rep;     // 3184 B
            alignas(16) float stage_x[9][32];  // 1152 B
            union {
                struct {
                    float scr_ry[9][32];
                    float scr_rv[32];
                    float scr_tyv[32];
                    float scr_uk[32];
                } p;
                float xattn_pad[424]; // 1696 B
            } ws;
        } r; // 6032 B
        struct {
            float pad_r[1508];     // 6032 B
            float lam_D[8][8];     // 256 B
            float lam_L[8][8];     // 256 B
            float lam_P[8][8];     // 256 B -> 6800 B
        } p1;
        struct {
            float stage_x0[32];                // 128 B
            float stage_x_4_to_7[4][9][32];    // 4608 B
            float stage_x_mid[9][32];          // 1152 B
            float d_x[9][32];                  // 1152 B
            float scr_x[9][32];                // 1152 B -> 8192 B
        } m;
    } u; // 8192 B
    float d_el[8][8];            // 256 B
    float d_mu[8];               // 32 B
    float d_lam[36];             // 144 B
    float d_v_prev[32];          // 128 B
    float d_jac_prev[32][8];     // 1024 B
    float lam_A[8][8];           // 256 B (also aliases v_kv_t[32] + v0_eff_t[32] before Phase 1 bwd)
    float lam_B[8][8];           // 256 B (also aliases dv_kv_tot[32] before Phase 1 bwd)
    float el_post[8][8];         // 256 B
    float mu_post[8];            // 32 B
    float d_mu_post[8];          // 32 B
    float d_occ[8];              // 32 B
    float r_t[8];                // 32 B
    float vec_a[8];              // 32 B
    float vec_b[8];              // 32 B
    float kv_s8_a[8];            // 32 B
    float kv_s8_b[8];            // 32 B
    float kv_s8_c[8];            // 32 B
    float kv_s16[16];            // 64 B
    float d_theta_q_loc[8];      // 32 B
    float d_z_loc[8];            // 32 B
    float d_z_read_loc[8];       // 32 B
    float d_u_loc[16];           // 64 B
    float d_gamma_attn_loc;      // 4 B
    float d_a_tmp;               // 4 B
    float d_kappa_ptr_loc;       // 4 B
    float d_rho_loc;             // 4 B
    float d_gam_t_loc;           // 4 B
    float d_theta_C_loc;         // 4 B
    float d_theta_kappa_loc;     // 4 B
    float d_theta_vip_loc;       // 4 B
    float d_b_open_loc;          // 4 B
    float d_a_step_acc;          // 4 B
    float d_eta_vip_loc;         // 4 B
    float d_b_bar_loc;           // 4 B -> 11,104 B
    float s_phi_mat[MAX_R_OPS * 64]; // 2,560 B
    float s_psi_mat[MAX_R_OPS * 64]; // 2,560 B
    float s_phi_t[64];           // 256 B
    float s_psi_t[64];           // 256 B
    float s_dphi_t[64];          // 256 B
    float s_dpsi_t[64];          // 256 B
    float s_p_anc[8][32];        // 1,024 B
    float s_p_cb[8][32];         // 1,024 B
    float s_dp_anc[8][32];       // 1,024 B
    float s_dp_cb[8][32];        // 1,024 B
    float s_aw[MAX_R_OPS];       // 40 B
    float s_pi_m[4];             // 16 B
    float s_alpha[8];            // 32 B
    float s_phi_mix[MAX_R_OPS];  // 40 B
    float s_psi_mix[MAX_R_OPS];  // 40 B
    float s_red[8][14];          // 448 B
    float s_pad_v137_1[2];         // 8 B -> total 21,968 B
};

static_assert(sizeof(StateCkptV133) == 3184, "StateCkptV133 size mismatch");
static_assert(sizeof(LocalSnapV133) == 2016, "LocalSnapV133 size mismatch");
static_assert(sizeof(StepTapeLightV133) == 1344, "StepTapeLightV133 size mismatch");
static_assert(sizeof(BwdFixedV137_1) == 21968, "BwdFixedV137_1 size mismatch");

__device__ __forceinline__ void monoid_bwd_phase3_v137_1(
    int bt_idx,
    float at,
    const float m_vec[8],
    const float el_xattn[8][8],
    const float* v0_eff_smem,
    const float* __restrict__ erase_logit,
    const float* __restrict__ c_cb,
    const float* __restrict__ torus_h,
    const float* __restrict__ root_z_h,
    const float* __restrict__ root_w_h,
    const float* __restrict__ w_q_h,
    const float* __restrict__ w_k_h,
    const float* __restrict__ w_v_h,
    float gamma_attn_h,
    BwdFixedV137_1& F,
    float* __restrict__ d_erase_logit,
    float* __restrict__ d_c_cb,
    float* __restrict__ d_torus_bh,
    float* __restrict__ d_B_schur_bh,
    float* __restrict__ d_wq_bh,
    float* __restrict__ d_wk_bh,
    float* __restrict__ d_wv_bh,
    float d_m_out[8],
    float& d_a_acc,
    int lane
) {
    const float* el_p = erase_logit + bt_idx * 8;
    const float* pa_p = &F.s_p_anc[0][0];
    const float* ccb_p = c_cb + bt_idx * 8;
    const float* pcb_p = &F.s_p_cb[0][0];
    const float* phi_p = F.s_phi_t;
    const float* psi_p = F.s_psi_t;
    float* x_scr = reinterpret_cast<float*>(&F.u.m.stage_x_4_to_7[1][0][0]);

    float v0_val = v0_eff_smem[lane];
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
            warp_xattn_fwd_warp0(F.u.m.stage_x_mid, el_xattn, w_q_h, w_k_h, w_v_h, gamma_attn_h, x_scr, lane);
            for (int c = 0; c < 9; ++c) F.u.m.scr_x[c][lane] = F.u.m.stage_x_mid[c][lane];
            __syncwarp(0xffffffffu);
        } else if (k >= 5) {
            for (int c = 0; c < 9; ++c) F.u.m.stage_x_4_to_7[k - 4][c][lane] = F.u.m.scr_x[c][lane];
            __syncwarp(0xffffffffu);
        }
        monoid_stage_fwd_one_warp0(
            k, F.u.m.scr_x, m_vec, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, at,
            torus_h, root_z_h, root_w_h, lane
        );
    }

    float* del_p = d_erase_logit + bt_idx * 8;
    float* dpa_p = &F.s_dp_anc[0][0];
    float* dccb_p = d_c_cb + bt_idx * 8;
    float* dpcb_p = &F.s_dp_cb[0][0];
    float* dphi_p = F.s_dphi_t;
    float* dpsi_p = F.s_dpsi_t;

    for (int k = 7; k >= 4; --k) {
        const float (*xin)[32] = (k == 4) ? F.u.m.stage_x_mid : F.u.m.stage_x_4_to_7[k - 4];
        monoid_stage_bwd_one_v133(
            k, xin, F.u.m.d_x, F.u.m.scr_x, m_vec,
            el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, at,
            torus_h, root_z_h, root_w_h,
            d_m_out, del_p, dpa_p, dccb_p, dpcb_p, dphi_p, dpsi_p, d_a_acc,
            d_torus_bh, d_B_schur_bh, lane
        );
        if (k == 4) {
            warp_xattn_bwd(
                F.u.m.stage_x_4_to_7[0], F.u.m.d_x, el_xattn,
                w_q_h, w_k_h, w_v_h, gamma_attn_h,
                F.d_el, d_wq_bh, d_wk_bh, d_wv_bh, F.d_gamma_attn_loc, x_scr, lane
            );
        }
    }

    F.u.m.scr_x[0][lane] = F.u.m.stage_x0[lane];
    for (int c = 1; c <= 8; ++c) F.u.m.scr_x[c][lane] = 0.0f;
    __syncwarp(0xffffffffu);
    for (int k = 0; k < 3; ++k) {
        monoid_stage_fwd_one_warp0(
            k, F.u.m.scr_x, m_vec, el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, at,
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
        monoid_stage_bwd_one_v133(
            k, xin, F.u.m.d_x, F.u.m.scr_x, m_vec,
            el_p, pa_p, ccb_p, pcb_p, phi_p, psi_p, at,
            torus_h, root_z_h, root_w_h,
            d_m_out, del_p, dpa_p, dccb_p, dpcb_p, dphi_p, dpsi_p, d_a_acc,
            d_torus_bh, d_B_schur_bh, lane
        );
    }
    if (lane == 0) F.d_a_step_acc += d_a_acc;
}

extern "C" __global__ void cabinet_v137_1_bwd_kernel(
    int B, int H_cab, int T, int ckpt_stride, int num_chunks, int r_ops, int has_init_state,
    int has_phi0, int has_occ0, int has_a_raw_override,
    int k0_per_batch, int v0_per_batch,
    int has_k_anchor, int ka_per_batch,
    int z_per_step, int z_read_per_step, int gamma_per_step, int u_per_step,
    float gamma_prior, float lambda_eq, float damping, float temp_r, float rho_persist,
    const float* __restrict__ v_seq,
    const float* __restrict__ v0_seq,
    const float* __restrict__ erase_logit,
    const float* __restrict__ aw,
    const float* __restrict__ c_cb,
    const float* __restrict__ pi_m,
    const float* __restrict__ alpha,
    const float* __restrict__ phi_mix,
    const float* __restrict__ psi_mix,
    const float* __restrict__ route_lie,
    const float* __restrict__ z_patron,
    const float* __restrict__ z_vip,
    const float* __restrict__ z_turn,
    const float* __restrict__ theta_C,
    const float* __restrict__ theta_kappa,
    const float* __restrict__ theta_vip,
    const float* __restrict__ eta_vip,
    const float* __restrict__ b_bar,
    const float* __restrict__ b_open,
    const float* __restrict__ a_raw_override,
    const float* __restrict__ k_t_arr,
    const float* __restrict__ q_t_arr,
    const float* __restrict__ v_t_arr,
    const float* __restrict__ z_slot,
    const float* __restrict__ z_read,
    const float* __restrict__ theta_rho,
    const float* __restrict__ kappa_ptr,
    const float* __restrict__ gamma_t_arr,
    const float* __restrict__ u_slot,
    const float* __restrict__ W_kv2lie,
    const float* __restrict__ K_mem_0,
    const float* __restrict__ K_anchor,
    const unsigned char* __restrict__ valid_blk,
    const float* __restrict__ torus_theta,
    const float* __restrict__ root_z,
    const float* __restrict__ root_w,
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    const float* __restrict__ gamma_attn_arr,
    const float* __restrict__ theta_q,
    const float* __restrict__ anchor_bank,
    const float* __restrict__ P_km,
    const float* __restrict__ phi_mat,
    const float* __restrict__ psi_mat,
    const StateCkptV133* __restrict__ ckpt_buf,
    const float* __restrict__ d_v_hat_seq,
    const float* __restrict__ d_mu_read_seq,
    const float* __restrict__ d_lam_diag_read_seq,
    const float* __restrict__ d_v_kv_seq,
    const float* __restrict__ d_phi_T,
    const float* __restrict__ d_occ_T,
    const float* __restrict__ d_K_mem_T,
    const float* __restrict__ d_V_mem_T,
    const float* __restrict__ d_el_T,
    const float* __restrict__ d_mu_T,
    const float* __restrict__ d_lam_T,
    const float* __restrict__ d_v_prev_T,
    const float* __restrict__ d_jac_prev_T,
    float* __restrict__ d_v_seq,
    float* __restrict__ d_v0_seq,
    float* __restrict__ d_erase_logit,
    float* __restrict__ d_aw,
    float* __restrict__ d_c_cb,
    float* __restrict__ d_pi_m,
    float* __restrict__ d_alpha,
    float* __restrict__ d_phi_mix,
    float* __restrict__ d_psi_mix,
    float* __restrict__ d_route_lie,
    float* __restrict__ d_z_patron,
    float* __restrict__ d_z_vip,
    float* __restrict__ d_z_turn,
    float* __restrict__ d_theta_C_per_bh,
    float* __restrict__ d_theta_kappa_per_bh,
    float* __restrict__ d_theta_vip_per_bh,
    float* __restrict__ d_eta_vip_per_bh,
    float* __restrict__ d_b_bar_per_bh,
    float* __restrict__ d_b_open_per_bh,
    float* __restrict__ d_a_raw_override,
    float* __restrict__ d_k_t,
    float* __restrict__ d_q_t,
    float* __restrict__ d_v_t,
    float* __restrict__ d_z_out,
    float* __restrict__ d_z_read_out,
    float* __restrict__ d_theta_rho_per_bh,
    float* __restrict__ d_kappa_ptr_per_bh,
    float* __restrict__ d_gamma_t_out,
    float* __restrict__ d_u_out,
    double* __restrict__ d_W_kv2lie_per_bh,
    float* __restrict__ d_K_mem_0,
    float* __restrict__ d_V_mem_0,
    float* __restrict__ d_K_anchor,
    float* __restrict__ d_phi_0,
    float* __restrict__ d_occ_0,
    float* __restrict__ d_torus_per_bh,
    float* __restrict__ d_B_schur_per_bh,
    float* __restrict__ d_wq_per_bh,
    float* __restrict__ d_wk_per_bh,
    float* __restrict__ d_wv_per_bh,
    float* __restrict__ d_gamma_per_bh,
    float* __restrict__ d_theta_q_per_bh,
    float* __restrict__ d_anchor_bank_bh,
    float* __restrict__ d_P_km_bh,
    float* __restrict__ d_phi_mat_bh,
    float* __restrict__ d_psi_mat_bh,
    float* __restrict__ d_el_0,
    float* __restrict__ d_mu_0,
    float* __restrict__ d_lam_0,
    float* __restrict__ d_v_prev_0,
    float* __restrict__ d_jac_prev_0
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
    const float* W_kv2lie_h = W_kv2lie + h * 1024;
    float gamma_attn_h = gamma_attn_arr[h];
    const float* theta_q_h = theta_q + h * 8;
    const float* anchor_bank_h = anchor_bank + h * (r_ops * 256);
    const float* P_km_h = P_km + h * 1024;
    const float* phi_mat_h = phi_mat + h * (r_ops * 64);
    const float* psi_mat_h = psi_mat + h * (r_ops * 64);
    float theta_rho_h = theta_rho[h];
    float rho_h = dev_sigmoid(theta_rho_h);
    float kappa_ptr_h = kappa_ptr[h];
    float theta_C_h = theta_C[h];
    float C_h = 8.0f * dev_sigmoid(theta_C_h);
    float theta_kappa_h = theta_kappa[h];
    float kappa_m_h = log1pf(expf(theta_kappa_h));
    float theta_vip_h = theta_vip[h];
    float gamma_vip_h = log1pf(expf(theta_vip_h));
    float eta_vip_h = eta_vip[h];
    float b_bar_h = b_bar[h];
    float b_open_h = b_open[h];
    float f_p = rho_persist;
    float fp2 = f_p * f_p;
    float alpha_p = 1.0f - f_p;
    float one_m_fp2 = 1.0f - fp2;

    float* d_torus_bh = d_torus_per_bh + bh * 64;
    float* d_B_schur_bh = d_B_schur_per_bh + bh * 4096;
    float* d_wq_bh = d_wq_per_bh + bh * 512;
    float* d_wk_bh = d_wk_per_bh + bh * 128;
    float* d_wv_bh = d_wv_per_bh + bh * 256;
    double* d_W_kv2lie_bh = d_W_kv2lie_per_bh + bh * 1024;

    extern __shared__ unsigned char smem_raw[];
    BwdFixedV137_1& F = *reinterpret_cast<BwdFixedV137_1*>(smem_raw);
    int n_sub = (ckpt_stride + 3) / 4;
    int n_sub_rem = (n_sub > 1) ? (n_sub - 1) : 0;
    size_t off = sizeof(BwdFixedV137_1);

    StateCkptV133* sub_ckpt = reinterpret_cast<StateCkptV133*>(smem_raw + off);
    off += (size_t)n_sub_rem * sizeof(StateCkptV133);

    LocalSnapV133* local_snaps = reinterpret_cast<LocalSnapV133*>(smem_raw + off);
    off += (size_t)3 * sizeof(LocalSnapV133);

    StepTapeLightV133* local_tape = reinterpret_cast<StepTapeLightV133*>(smem_raw + off);

    int mat_elems = r_ops * 64;
    for (int idx = tid; idx < mat_elems; idx += 256) {
        F.s_phi_mat[idx] = phi_mat_h[idx];
        F.s_psi_mat[idx] = psi_mat_h[idx];
    }
    float anc_reg[MAX_R_OPS];
    #pragma unroll
    for (int r = 0; r < MAX_R_OPS; ++r) {
        anc_reg[r] = (r < r_ops) ? anchor_bank_h[r * 256 + tid] : 0.0f;
    }
    float pkm_reg[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) pkm_reg[m] = P_km_h[m * 256 + tid];

    double d_anc_acc[MAX_R_OPS];
    #pragma unroll
    for (int r = 0; r < MAX_R_OPS; ++r) d_anc_acc[r] = 0.0;
    double d_pkm_acc[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) d_pkm_acc[m] = 0.0;
    double d_phi_mat_acc[3] = {0.0, 0.0, 0.0};
    double d_psi_mat_acc[3] = {0.0, 0.0, 0.0};

    for (int idx = tid; idx < 4 * 1024; idx += 256) d_B_schur_bh[idx] = 0.0f;
    for (int idx = tid; idx < 1024; idx += 256) d_W_kv2lie_bh[idx] = 0.0;
    for (int idx = tid; idx < 16 * 32; idx += 256) d_wq_bh[idx] = 0.0f;
    if (tid < 128) d_wk_bh[tid] = 0.0f;
    d_wv_bh[tid] = 0.0f;
    if (tid < 64) d_torus_bh[tid] = 0.0f;
    if (tid < 8) {
        F.d_theta_q_loc[tid] = 0.0f;
        F.d_z_loc[tid] = 0.0f;
        F.d_z_read_loc[tid] = 0.0f;
    }
    if (tid < 16) F.d_u_loc[tid] = 0.0f;
    if (tid == 0) {
        F.d_gamma_attn_loc = 0.0f;
        F.d_kappa_ptr_loc = 0.0f;
        F.d_rho_loc = 0.0f;
        F.d_gam_t_loc = 0.0f;
        F.d_theta_C_loc = 0.0f;
        F.d_theta_kappa_loc = 0.0f;
        F.d_theta_vip_loc = 0.0f;
        F.d_eta_vip_loc = 0.0f;
        F.d_b_bar_loc = 0.0f;
        F.d_b_open_loc = 0.0f;
        F.d_a_step_acc = 0.0f;
    }

    for (int idx = tid; idx < T * 32; idx += 256) {
        d_v_seq[bh * T * 32 + idx] = 0.0f;
        d_v0_seq[bh * T * 32 + idx] = 0.0f;
        d_v_t[bh * T * 32 + idx] = 0.0f;
    }
    for (int idx = tid; idx < T * 16; idx += 256) {
        d_k_t[bh * T * 16 + idx] = 0.0f;
        d_q_t[bh * T * 16 + idx] = 0.0f;
        if (u_per_step) d_u_out[bh * T * 16 + idx] = 0.0f;
    }
    for (int idx = tid; idx < T * 8; idx += 256) {
        d_erase_logit[bh * T * 8 + idx] = 0.0f;
        d_c_cb[bh * T * 8 + idx] = 0.0f;
        d_alpha[bh * T * 8 + idx] = 0.0f;
        d_route_lie[bh * T * 8 + idx] = 0.0f;
        if (z_per_step) d_z_out[bh * T * 8 + idx] = 0.0f;
        if (z_read_per_step) d_z_read_out[bh * T * 8 + idx] = 0.0f;
    }
    for (int idx = tid; idx < T * r_ops; idx += 256) {
        d_aw[bh * T * r_ops + idx] = 0.0f;
        d_phi_mix[bh * T * r_ops + idx] = 0.0f;
        d_psi_mix[bh * T * r_ops + idx] = 0.0f;
    }
    for (int idx = tid; idx < T * 4; idx += 256) {
        d_pi_m[bh * T * 4 + idx] = 0.0f;
    }
    for (int idx = tid; idx < T; idx += 256) {
        d_z_patron[bh * T + idx] = 0.0f;
        d_z_vip[bh * T + idx] = 0.0f;
        d_z_turn[bh * T + idx] = 0.0f;
        if (has_a_raw_override) d_a_raw_override[bh * T + idx] = 0.0f;
        if (gamma_per_step) d_gamma_t_out[bh * T + idx] = 0.0f;
    }

    if (tid < 64) F.d_el[tid >> 3][tid & 7] = d_el_T[bh * 64 + tid];
    if (tid < 8) {
        F.d_mu[tid] = d_mu_T[bh * 8 + tid];
        F.d_occ[tid] = d_occ_T[bh * 8 + tid];
    }
    if (tid < 36) {
        int r, c;
        sym_rc(tid, r, c);
        float g_rc = d_lam_T[bh * 64 + r * 8 + c];
        float g_cr = d_lam_T[bh * 64 + c * 8 + r];
        F.d_lam[tid] = (r == c) ? g_rc : (g_rc + g_cr);
    }
    if (tid < 32) F.d_v_prev[tid] = d_v_prev_T[bh * 32 + tid];
    F.d_jac_prev[tid >> 3][tid & 7] = d_jac_prev_T[bh * 256 + tid];

    // Part B state grads kept strictly in warp registers (dphi_reg owned by tid == 64)!
    float dK_reg = (lane < 16) ? d_K_mem_T[bh * 128 + warp * 16 + lane] : 0.0f;
    float dV_reg = d_V_mem_T[bh * 256 + warp * 32 + lane];
    float dphi_reg = (tid == 64) ? d_phi_T[bh] : 0.0f;
    float k_anchor_reg = 0.0f;
    if (lane < 16) {
        if (has_k_anchor) {
            int ka_off = ka_per_batch ? (bh * 128 + warp * 16 + lane) : (h * 128 + warp * 16 + lane);
            k_anchor_reg = K_anchor[ka_off];
        } else {
            int k_off = k0_per_batch ? (bh * 128 + warp * 16 + lane) : (h * 128 + warp * 16 + lane);
            k_anchor_reg = K_mem_0[k_off];
        }
    }
    float d_k_anchor_reg = 0.0f;
    __syncthreads();

    for (int ch = num_chunks - 1; ch >= 0; --ch) {
        int t_start = ch * ckpt_stride;
        int n_steps = T - t_start;
        if (n_steps > ckpt_stride) n_steps = ckpt_stride;

        // 1. Forward replay across chunk `ch` to populate sub_ckpt[0..n_sub_rem-1]
        load_ckpt_v133(&ckpt_buf[bh * num_chunks + ch], F.u.r.rep, tid);
        __syncthreads();

        float k_reg = (lane < 16) ? F.u.r.rep.k_mem[warp][lane] : 0.0f;
        float v_reg = F.u.r.rep.v_mem[warp][lane];
        float occ_reg = F.u.r.rep.occ[warp];
        float phi_reg = F.u.r.rep.phi;

        for (int s = 0; s < n_steps; ++s) {
            int t = t_start + s;
            int bt_idx = bh * T + t;
            if ((s & 3) == 0 && s > 0) {
                int sb_m1 = (s >> 2) - 1;
                save_ckpt_v133(F.u.r.rep, &sub_ckpt[sb_m1], k_reg, v_reg, occ_reg, phi_reg, warp, lane, tid);
            }
            __syncthreads();

            int val = (valid_blk[b * T + t] != 0) ? 1 : 0;
            if (!val) continue;

            // Bwd rematerialization site 1: top-of-valid-step rho_persist fade
            occ_reg = f_p * occ_reg;
            v_reg = f_p * v_reg;
            if (tid < 8) F.u.r.rep.mu[tid] = f_p * F.u.r.rep.mu[tid];
            if (tid < 64) F.u.r.rep.el[tid >> 3][tid & 7] = f_p * F.u.r.rep.el[tid >> 3][tid & 7];
            if (tid < 36) {
                int r, c;
                sym_rc(tid, r, c);
                F.u.r.rep.lam[tid] = fp2 * F.u.r.rep.lam[tid] + ((r == c) ? (one_m_fp2 * 0.35f) : 0.0f);
            }
            {
                float k_mix = (lane < 16) ? (f_p * k_reg + alpha_p * k_anchor_reg) : 0.0f;
                float km_norm_sq = warp_sum32(k_mix * k_mix);
                float km_inv_r = rsqrtf(km_norm_sq + 1e-6f);
                float k_nrm = k_mix * km_inv_r;
                if (lane < 16) k_reg = k_reg + alpha_p * (k_nrm - k_reg);
            }

            if (lane == 0) F.r_t[warp] = occ_reg;
            if (tid < 8) {
                F.s_alpha[tid] = __ldg(&alpha[bt_idx * 8 + tid]);
            }
            if (tid < r_ops) {
                F.s_aw[tid] = __ldg(&aw[bt_idx * r_ops + tid]);
                F.s_phi_mix[tid] = __ldg(&phi_mix[bt_idx * r_ops + tid]);
                F.s_psi_mix[tid] = __ldg(&psi_mix[bt_idx * r_ops + tid]);
            }
            if (tid < 4) {
                F.s_pi_m[tid] = __ldg(&pi_m[bt_idx * 4 + tid]);
            }
            __syncthreads();
            float O_prev = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) O_prev += F.r_t[j];
            float P_prev = kappa_m_h * log1pf(expf(O_prev - C_h));
            float a_raw = 0.0f;
            if (has_a_raw_override) {
                a_raw = __ldg(&a_raw_override[bt_idx]);
            } else {
                float u_a = __ldg(&z_patron[bt_idx]) + b_open_h - P_prev;
                float sig_ua = dev_sigmoid(u_a);
                a_raw = sig_ua * sig_ua;
            }
            float a_t = (1.05f * a_raw * a_raw) / (a_raw + 0.05f);

            // Part B forward step in registers
            phi_reg = phi_reg + PI_OVER_4 * a_t * rho_h;
            float v_vip = dev_sigmoid(__ldg(&z_vip[bt_idx]));
            if (lane == 0) {
                float z_val = z_per_step ? __ldg(&z_slot[bt_idx * 8 + warp]) : __ldg(&z_slot[h * 8 + warp]);
                F.kv_s8_a[warp] = z_val + kappa_ptr_h * cosf(phi_reg - PI_OVER_4 * (float)warp)
                                  + eta_vip_h * (2.0f * v_vip - 1.0f) - gamma_vip_h * occ_reg;
            }
            __syncthreads();

            if (tid == 0) {
                float r_bar_tmp = 0.0f;
                softmax9_inplace(F.kv_s8_a, b_bar_h, F.kv_s8_b, r_bar_tmp);
            }
            __syncthreads();

            {
                float r_s = F.kv_s8_b[warp];
                float g_kv_s = a_t * r_s;
                float delta_turn = 0.25f * dev_sigmoid(__ldg(&z_turn[bt_idx]));
                float turn_s = a_t * delta_turn * (1.0f - r_s) * (1.0f - 0.85f * occ_reg);
                float o_tilde_s = (1.0f - turn_s) * occ_reg;
                occ_reg = o_tilde_s + g_kv_s * (1.0f - o_tilde_s);

                float kt_raw = (lane < 16) ? __ldg(&k_t_arr[bt_idx * 16 + lane]) : 0.0f;
                float kt_mean = warp_sum32(kt_raw) * 0.0625f;
                float kt_val = (lane < 16) ? (kt_raw - kt_mean) : 0.0f;
                float k_norm_sq = warp_sum32(kt_val * kt_val);
                float k_unit = kt_val * rsqrtf(k_norm_sq + 1e-6f);
                float k_blend = (1.0f - g_kv_s) * k_reg + g_kv_s * k_unit;
                float kb_norm_sq = warp_sum32(k_blend * k_blend);
                float kb_inv_norm = rsqrtf(kb_norm_sq + 1e-6f);
                float k_normed = k_blend * kb_inv_norm;
                float eta_k = (1.02f * g_kv_s) / (g_kv_s + 0.02f);
                k_reg = k_reg + eta_k * (k_normed - k_reg);

                int p = lane >> 1;
                int is_odd = lane & 1;
                float gam_val = gamma_per_step ? __ldg(&gamma_t_arr[bt_idx]) : __ldg(&gamma_t_arr[h]);
                float u_val = u_per_step ? __ldg(&u_slot[bt_idx * 16 + p]) : __ldg(&u_slot[h * 16 + p]);
                float tau_p = 0.5f * (a_t * gam_val) * u_val;
                float inv = 1.0f / (1.0f + tau_p * tau_p);
                float ca = (1.0f - tau_p * tau_p) * inv;
                float sa = 2.0f * tau_p * inv;
                float vp_sh = __shfl_xor_sync(0xffffffffu, v_reg, 1);
                float v_rot = is_odd ? (sa * vp_sh + ca * v_reg) : (ca * v_reg - sa * vp_sh);
                float vt_val = __ldg(&v_t_arr[bt_idx * 32 + lane]);
                v_reg = (1.0f - g_kv_s) * v_rot + g_kv_s * vt_val;

                float qt_val = (lane < 16) ? __ldg(&q_t_arr[bt_idx * 16 + lane]) : 0.0f;
                float dot_q = warp_sum32(qt_val * k_reg);
                if (lane == 0) {
                    float zr_val = z_read_per_step ? __ldg(&z_read[bt_idx * 8 + warp]) : __ldg(&z_read[h * 8 + warp]);
                    F.kv_s8_a[warp] = dot_q * temp_r + zr_val;
                }
            }
            __syncthreads();

            if (tid == 0) softmax8_inplace(F.kv_s8_a, F.kv_s8_b);
            __syncthreads();

            F.u.r.ws.p.scr_ry[warp][lane] = F.kv_s8_b[warp] * v_reg;
            __syncthreads();

            {
                float vr = 0.0f;
                #pragma unroll
                for (int sl = 0; sl < 8; ++sl) vr += F.u.r.ws.p.scr_ry[sl][lane];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int d = warp * 4 + i;
                    float acc = warp_sum32(__ldg(&W_kv2lie_h[d * 32 + lane]) * vr);
                    if (lane == 0) F.u.r.stage_x[0][d] = v0_seq[bt_idx * 32 + d] + acc;
                }
                if (warp >= 1) F.u.r.stage_x[warp][lane] = 0.0f;
                if (warp == 0) F.u.r.stage_x[8][lane] = 0.0f;
            }
            __syncthreads();

            if (F.u.r.rep.started) {
                eval_phase1_v133(
                    bt_idx, a_t, lambda_eq, damping,
                    v_seq, theta_q_h, F.u.r.rep.lam, F.u.r.rep.v_prev, F.u.r.rep.jac_prev,
                    F.lam_A, F.lam_B, F.u.p1.lam_L, F.u.p1.lam_P, F.u.p1.lam_D, F.vec_b, F.vec_a, tid
                );
                if (tid < 8) {
                    F.r_t[tid] = route_lie[bt_idx * 8 + tid];
                    F.u.r.rep.mu[tid] += F.vec_b[tid];
                }
                if (tid < 36) {
                    int r, c;
                    sym_rc(tid, r, c);
                    F.u.r.rep.lam[tid] = F.lam_B[r][c];
                }
                __syncthreads();
                if (tid < 64) {
                    int sl = tid >> 3, k = tid & 7;
                    F.u.r.rep.el[sl][k] += F.r_t[sl] * F.vec_b[k];
                }
            }
            {
                float pak = 0.0f;
                #pragma unroll
                for (int r = 0; r < MAX_R_OPS; ++r) {
                    if (r < r_ops) pak = fmaf(F.s_aw[r], anc_reg[r], pak);
                }
                F.s_p_anc[warp][lane] = pak;

                float pcb = 0.0f;
                #pragma unroll
                for (int m = 0; m < 4; ++m) pcb = fmaf(F.s_pi_m[m], pkm_reg[m], pcb);
                F.s_p_cb[warp][lane] = pcb;

                if (tid < 64) {
                    int k_idx = tid >> 3;
                    int l_idx = tid & 7;
                    float ph_v = 0.0f;
                    float ps_v = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < MAX_R_OPS; ++r) {
                        if (r < r_ops) {
                            int idx_rk = r * 64 + tid;
                            ph_v = fmaf(F.s_phi_mix[r], F.s_phi_mat[idx_rk], ph_v);
                            ps_v = fmaf(F.s_psi_mix[r], F.s_psi_mat[idx_rk], ps_v);
                        }
                    }
                    if (k_idx == l_idx) ph_v += F.s_alpha[k_idx];
                    F.s_phi_t[tid] = ph_v;
                    F.s_psi_t[tid] = ps_v;
                }
            }
            __syncthreads();

            for (int k = 0; k < 8; ++k) {
                if (k == 4) {
                    xattn_fwd_8warp(
                        F.u.r.stage_x, F.u.r.rep.el, w_q_h, w_k_h, w_v_h, gamma_attn_h,
                        F.u.r.ws.xattn_pad, tid
                    );
                }
                monoid_stage_fwd_one_8warp(
                    k, F.u.r.stage_x, F.u.r.ws.p.scr_ry, F.u.r.ws.p.scr_rv, F.u.r.ws.p.scr_tyv, F.u.r.ws.p.scr_uk,
                    F.u.r.rep.mu, erase_logit + bt_idx * 8, &F.s_p_anc[0][0],
                    c_cb + bt_idx * 8, &F.s_p_cb[0][0],
                    F.s_phi_t, F.s_psi_t, a_t,
                    torus_h, root_z_h, root_w_h, 32, tid
                );
            }

            if (tid < 32) F.u.r.rep.v_prev[tid] = F.u.r.stage_x[0][tid];
            F.u.r.rep.jac_prev[tid >> 3][tid & 7] = F.u.r.stage_x[1 + (tid & 7)][tid >> 3];
            if (tid == 0) F.u.r.rep.started = 1;
            __syncthreads();
        }

        // 2. Reverse pass across 4-step sub-blocks
        int max_sb = (n_steps - 1) >> 2;
        for (int sb = max_sb; sb >= 0; --sb) {
            int s0 = sb * 4;
            int s1 = s0 + 4;
            if (s1 > n_steps) s1 = n_steps;

            const StateCkptV133* sb_src = (sb == 0) ? &ckpt_buf[bh * num_chunks + ch] : &sub_ckpt[sb - 1];
            load_ckpt_v133(sb_src, F.u.r.rep, tid);
            __syncthreads();
            k_reg = (lane < 16) ? F.u.r.rep.k_mem[warp][lane] : 0.0f;
            v_reg = F.u.r.rep.v_mem[warp][lane];
            occ_reg = F.u.r.rep.occ[warp];
            phi_reg = F.u.r.rep.phi;

            // Forward replay `s1 - s0 <= 4` steps to populate local_snaps[0..2] & local_tape[0..3]
            for (int ss = s0; ss < s1; ++ss) {
                int ls = ss - s0;
                int t = t_start + ss;
                int bt_idx = bh * T + t;

                if (ls > 0) {
                    LocalSnapV133* sn = &local_snaps[ls - 1];
                    float* sn_f = reinterpret_cast<float*>(sn);
                    float* rep_f = reinterpret_cast<float*>(&F.u.r.rep);
                    if (tid < 108) sn_f[tid] = rep_f[tid];
                    if (lane < 16) sn->k_mem[warp][lane] = k_reg;
                    sn->v_mem[warp][lane] = v_reg;
                    if (lane == 0) sn->occ[warp] = occ_reg;
                    if (tid == 0) sn->phi = phi_reg;
                }

                if (tid < 32) local_tape[ls].v_prev_in[tid] = F.u.r.rep.v_prev[tid];
                local_tape[ls].jac_prev_in[tid >> 3][tid & 7] = F.u.r.rep.jac_prev[tid >> 3][tid & 7];
                int val = (valid_blk[b * T + t] != 0) ? 1 : 0;
                int cont = (val && F.u.r.rep.started) ? 1 : 0;
                if (tid == 0) {
                    local_tape[ls].started_in = F.u.r.rep.started;
                    local_tape[ls].cont = cont;
                    local_tape[ls].valid = val;
                }
                __syncthreads();
                if (!val) continue;

                // Bwd rematerialization site 2: top-of-valid-step rho_persist fade
                occ_reg = f_p * occ_reg;
                v_reg = f_p * v_reg;
                if (tid < 8) F.u.r.rep.mu[tid] = f_p * F.u.r.rep.mu[tid];
                if (tid < 64) F.u.r.rep.el[tid >> 3][tid & 7] = f_p * F.u.r.rep.el[tid >> 3][tid & 7];
                if (tid < 36) {
                    int r, c;
                    sym_rc(tid, r, c);
                    F.u.r.rep.lam[tid] = fp2 * F.u.r.rep.lam[tid] + ((r == c) ? (one_m_fp2 * 0.35f) : 0.0f);
                }
                {
                    float k_mix = (lane < 16) ? (f_p * k_reg + alpha_p * k_anchor_reg) : 0.0f;
                    float km_norm_sq = warp_sum32(k_mix * k_mix);
                    float km_inv_r = rsqrtf(km_norm_sq + 1e-6f);
                    float k_nrm = k_mix * km_inv_r;
                    if (lane < 16) k_reg = k_reg + alpha_p * (k_nrm - k_reg);
                }

                if (lane == 0) F.r_t[warp] = occ_reg;
                if (ss < s1 - 1) {
                    if (tid < 8) {
                        F.s_alpha[tid] = __ldg(&alpha[bt_idx * 8 + tid]);
                    }
                    if (tid < r_ops) {
                        F.s_aw[tid] = __ldg(&aw[bt_idx * r_ops + tid]);
                        F.s_phi_mix[tid] = __ldg(&phi_mix[bt_idx * r_ops + tid]);
                        F.s_psi_mix[tid] = __ldg(&psi_mix[bt_idx * r_ops + tid]);
                    }
                    if (tid < 4) {
                        F.s_pi_m[tid] = __ldg(&pi_m[bt_idx * 4 + tid]);
                    }
                }
                __syncthreads();
                float O_prev = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) O_prev += F.r_t[j];
                float P_prev = kappa_m_h * log1pf(expf(O_prev - C_h));
                float a_raw = 0.0f;
                if (has_a_raw_override) {
                    a_raw = __ldg(&a_raw_override[bt_idx]);
                } else {
                    float u_a = __ldg(&z_patron[bt_idx]) + b_open_h - P_prev;
                    float sig_ua = dev_sigmoid(u_a);
                    a_raw = sig_ua * sig_ua;
                }
                float a_t = (1.05f * a_raw * a_raw) / (a_raw + 0.05f);

                if (ss < s1 - 1) {
                    phi_reg = phi_reg + PI_OVER_4 * a_t * rho_h;
                    float v_vip = dev_sigmoid(__ldg(&z_vip[bt_idx]));
                    if (lane == 0) {
                        float z_val = z_per_step ? __ldg(&z_slot[bt_idx * 8 + warp]) : __ldg(&z_slot[h * 8 + warp]);
                        F.kv_s8_a[warp] = z_val + kappa_ptr_h * cosf(phi_reg - PI_OVER_4 * (float)warp)
                                          + eta_vip_h * (2.0f * v_vip - 1.0f) - gamma_vip_h * occ_reg;
                    }
                    __syncthreads();

                    if (tid == 0) {
                        float r_bar_tmp = 0.0f;
                        softmax9_inplace(F.kv_s8_a, b_bar_h, F.kv_s8_b, r_bar_tmp);
                    }
                    __syncthreads();

                    {
                        float r_s = F.kv_s8_b[warp];
                        float g_kv_s = a_t * r_s;
                        float delta_turn = 0.25f * dev_sigmoid(__ldg(&z_turn[bt_idx]));
                        float turn_s = a_t * delta_turn * (1.0f - r_s) * (1.0f - 0.85f * occ_reg);
                        float o_tilde_s = (1.0f - turn_s) * occ_reg;
                        occ_reg = o_tilde_s + g_kv_s * (1.0f - o_tilde_s);

                        float kt_raw = (lane < 16) ? __ldg(&k_t_arr[bt_idx * 16 + lane]) : 0.0f;
                        float kt_mean = warp_sum32(kt_raw) * 0.0625f;
                        float kt_val = (lane < 16) ? (kt_raw - kt_mean) : 0.0f;
                        float k_norm_sq = warp_sum32(kt_val * kt_val);
                        float k_unit = kt_val * rsqrtf(k_norm_sq + 1e-6f);
                        float k_blend = (1.0f - g_kv_s) * k_reg + g_kv_s * k_unit;
                        float kb_norm_sq = warp_sum32(k_blend * k_blend);
                        float kb_inv_norm = rsqrtf(kb_norm_sq + 1e-6f);
                        float k_normed = k_blend * kb_inv_norm;
                        float eta_k = (1.02f * g_kv_s) / (g_kv_s + 0.02f);
                        k_reg = k_reg + eta_k * (k_normed - k_reg);

                        int p = lane >> 1;
                        int is_odd = lane & 1;
                        float gam_val = gamma_per_step ? __ldg(&gamma_t_arr[bt_idx]) : __ldg(&gamma_t_arr[h]);
                        float u_val = u_per_step ? __ldg(&u_slot[bt_idx * 16 + p]) : __ldg(&u_slot[h * 16 + p]);
                        float tau_p = 0.5f * (a_t * gam_val) * u_val;
                        float inv = 1.0f / (1.0f + tau_p * tau_p);
                        float ca = (1.0f - tau_p * tau_p) * inv;
                        float sa = 2.0f * tau_p * inv;
                        float vp_sh = __shfl_xor_sync(0xffffffffu, v_reg, 1);
                        float v_rot = is_odd ? (sa * vp_sh + ca * v_reg) : (ca * v_reg - sa * vp_sh);
                        float vt_val = __ldg(&v_t_arr[bt_idx * 32 + lane]);
                        v_reg = (1.0f - g_kv_s) * v_rot + g_kv_s * vt_val;

                        float qt_val = (lane < 16) ? __ldg(&q_t_arr[bt_idx * 16 + lane]) : 0.0f;
                        float dot_q = warp_sum32(qt_val * k_reg);
                        if (lane == 0) {
                            float zr_val = z_read_per_step ? __ldg(&z_read[bt_idx * 8 + warp]) : __ldg(&z_read[h * 8 + warp]);
                            F.kv_s8_a[warp] = dot_q * temp_r + zr_val;
                        }
                    }
                    __syncthreads();

                    if (tid == 0) softmax8_inplace(F.kv_s8_a, F.kv_s8_b);
                    __syncthreads();

                    F.u.r.ws.p.scr_ry[warp][lane] = F.kv_s8_b[warp] * v_reg;
                    __syncthreads();

                    {
                        float vr = 0.0f;
                        #pragma unroll
                        for (int sl = 0; sl < 8; ++sl) vr += F.u.r.ws.p.scr_ry[sl][lane];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            int d = warp * 4 + i;
                            float acc = warp_sum32(__ldg(&W_kv2lie_h[d * 32 + lane]) * vr);
                            if (lane == 0) F.u.r.stage_x[0][d] = v0_seq[bt_idx * 32 + d] + acc;
                        }
                        if (warp >= 1) F.u.r.stage_x[warp][lane] = 0.0f;
                        if (warp == 0) F.u.r.stage_x[8][lane] = 0.0f;
                    }
                    {
                        float pak = 0.0f;
                        #pragma unroll
                        for (int r = 0; r < MAX_R_OPS; ++r) {
                            if (r < r_ops) pak = fmaf(F.s_aw[r], anc_reg[r], pak);
                        }
                        F.s_p_anc[warp][lane] = pak;

                        float pcb = 0.0f;
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) pcb = fmaf(F.s_pi_m[m], pkm_reg[m], pcb);
                        F.s_p_cb[warp][lane] = pcb;

                        if (tid < 64) {
                            int k_idx = tid >> 3;
                            int l_idx = tid & 7;
                            float ph_v = 0.0f;
                            float ps_v = 0.0f;
                            #pragma unroll
                            for (int r = 0; r < MAX_R_OPS; ++r) {
                                if (r < r_ops) {
                                    int idx_rk = r * 64 + tid;
                                    ph_v = fmaf(F.s_phi_mix[r], F.s_phi_mat[idx_rk], ph_v);
                                    ps_v = fmaf(F.s_psi_mix[r], F.s_psi_mat[idx_rk], ps_v);
                                }
                            }
                            if (k_idx == l_idx) ph_v += F.s_alpha[k_idx];
                            F.s_phi_t[tid] = ph_v;
                            F.s_psi_t[tid] = ps_v;
                        }
                    }
                    __syncthreads();
                }

                if (cont) {
                    eval_phase1_v133(
                        bt_idx, a_t, lambda_eq, damping,
                        v_seq, theta_q_h, F.u.r.rep.lam, F.u.r.rep.v_prev, F.u.r.rep.jac_prev,
                        F.lam_A, F.lam_B, F.u.p1.lam_L, F.u.p1.lam_P, F.u.p1.lam_D, F.vec_b, F.vec_a, tid
                    );
                    if (tid < 8) local_tape[ls].delta[tid] = F.vec_b[tid];
                    if (tid < 36) {
                        int r, c; sym_rc(tid, r, c);
                        local_tape[ls].lam_upd[tid] = F.lam_B[r][c];
                    }
                    if (ss < s1 - 1) {
                        if (tid < 8) {
                            F.r_t[tid] = route_lie[bt_idx * 8 + tid];
                            F.u.r.rep.mu[tid] += F.vec_b[tid];
                        }
                        if (tid < 36) {
                            int r, c; sym_rc(tid, r, c);
                            F.u.r.rep.lam[tid] = F.lam_B[r][c];
                        }
                        __syncthreads();
                        if (tid < 64) {
                            int sl = tid >> 3, k = tid & 7;
                            F.u.r.rep.el[sl][k] += F.r_t[sl] * F.vec_b[k];
                        }
                    }
                    __syncthreads();
                }

                if (ss < s1 - 1) {
                    for (int k = 0; k < 8; ++k) {
                        if (k == 4) {
                            xattn_fwd_8warp(
                                F.u.r.stage_x, F.u.r.rep.el, w_q_h, w_k_h, w_v_h, gamma_attn_h,
                                F.u.r.ws.xattn_pad, tid
                            );
                        }
                        monoid_stage_fwd_one_8warp(
                            k, F.u.r.stage_x, F.u.r.ws.p.scr_ry, F.u.r.ws.p.scr_rv, F.u.r.ws.p.scr_tyv, F.u.r.ws.p.scr_uk,
                            F.u.r.rep.mu, erase_logit + bt_idx * 8, &F.s_p_anc[0][0],
                            c_cb + bt_idx * 8, &F.s_p_cb[0][0],
                            F.s_phi_t, F.s_psi_t, a_t,
                            torus_h, root_z_h, root_w_h, 32, tid
                        );
                    }
                    if (tid < 32) F.u.r.rep.v_prev[tid] = F.u.r.stage_x[0][tid];
                    F.u.r.rep.jac_prev[tid >> 3][tid & 7] = F.u.r.stage_x[1 + (tid & 7)][tid >> 3];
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
                        d_v_t[bt_idx * 32 + tid] += d_v_kv_seq[bt_idx * 32 + tid];
                    }
                    __syncthreads();
                    continue;
                }

                const LocalSnapV133* snap_p = (ls > 0)
                    ? &local_snaps[ls - 1]
                    : reinterpret_cast<const LocalSnapV133*>(sb_src);

                // ---- Step A: Fire-Marshal + Part B forward recompute -> v_kv_t & v0_eff_t ----
                // Bwd rematerialization site 3: top-of-valid-step rho_persist fade
                float occ_old = f_p * snap_p->occ[warp];
                float O_prev = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) O_prev += f_p * snap_p->occ[j];
                float P_prev = kappa_m_h * log1pf(expf(O_prev - C_h));
                float sig_ua = 0.0f;
                float a_raw = 0.0f;
                if (has_a_raw_override) {
                    a_raw = __ldg(&a_raw_override[bt_idx]);
                } else {
                    float u_a = __ldg(&z_patron[bt_idx]) + b_open_h - P_prev;
                    sig_ua = dev_sigmoid(u_a);
                    a_raw = sig_ua * sig_ua;
                }
                float a_t = (1.05f * a_raw * a_raw) / (a_raw + 0.05f);

                float k_prev_step = (lane < 16) ? snap_p->k_mem[warp][lane] : 0.0f;
                float k_mix_fade = (lane < 16) ? (f_p * k_prev_step + alpha_p * k_anchor_reg) : 0.0f;
                float km_fade_norm_sq = warp_sum32(k_mix_fade * k_mix_fade);
                float km_fade_inv_r = rsqrtf(km_fade_norm_sq + 1e-6f);
                float k_nrm_fade = k_mix_fade * km_fade_inv_r;
                float k_old = (lane < 16) ? (k_prev_step + alpha_p * (k_nrm_fade - k_prev_step)) : 0.0f;
                float v_old = f_p * snap_p->v_mem[warp][lane];
                float phi_old = snap_p->phi;
                float phi_new = phi_old + PI_OVER_4 * a_t * rho_h;

                float kt_raw = (lane < 16) ? __ldg(&k_t_arr[bt_idx * 16 + lane]) : 0.0f;
                float kt_mean = warp_sum32(kt_raw) * 0.0625f;
                float kt_val = (lane < 16) ? (kt_raw - kt_mean) : 0.0f;
                float qt_val = (lane < 16) ? __ldg(&q_t_arr[bt_idx * 16 + lane]) : 0.0f;
                float vt_val = __ldg(&v_t_arr[bt_idx * 32 + lane]);
                float gam_val = gamma_per_step ? __ldg(&gamma_t_arr[bt_idx]) : __ldg(&gamma_t_arr[h]);
                int p = lane >> 1;
                int is_odd = lane & 1;
                float u_val = u_per_step ? __ldg(&u_slot[bt_idx * 16 + p]) : __ldg(&u_slot[h * 16 + p]);

                float sig_vip = dev_sigmoid(__ldg(&z_vip[bt_idx]));
                if (lane == 0) {
                    float z_val = z_per_step ? __ldg(&z_slot[bt_idx * 8 + warp]) : __ldg(&z_slot[h * 8 + warp]);
                    F.kv_s8_a[warp] = z_val + kappa_ptr_h * cosf(phi_new - PI_OVER_4 * (float)warp)
                                      + eta_vip_h * (2.0f * sig_vip - 1.0f) - gamma_vip_h * occ_old;
                }
                if (tid < 8) {
                    F.s_alpha[tid] = __ldg(&alpha[bt_idx * 8 + tid]);
                }
                if (tid < r_ops) {
                    F.s_aw[tid] = __ldg(&aw[bt_idx * r_ops + tid]);
                    F.s_phi_mix[tid] = __ldg(&phi_mix[bt_idx * r_ops + tid]);
                    F.s_psi_mix[tid] = __ldg(&psi_mix[bt_idx * r_ops + tid]);
                }
                if (tid < 4) {
                    F.s_pi_m[tid] = __ldg(&pi_m[bt_idx * 4 + tid]);
                }
                __syncthreads();
                if (tid == 0) {
                    float r_bar_tmp = 0.0f;
                    softmax9_inplace(F.kv_s8_a, b_bar_h, F.kv_s8_c, r_bar_tmp); // kv_s8_c = r_s
                    F.kv_s16[0] = r_bar_tmp;
                }
                __syncthreads();
                float r_bar_step = F.kv_s16[0];

                float r_s = F.kv_s8_c[warp];
                float g_kv_s = a_t * r_s;
                float k_norm_sq = warp_sum32(kt_val * kt_val);
                float k_inv_norm = rsqrtf(k_norm_sq + 1e-6f);
                float k_unit = kt_val * k_inv_norm;
                float k_blend = (1.0f - g_kv_s) * k_old + g_kv_s * k_unit;
                float kb_norm_sq = warp_sum32(k_blend * k_blend);
                float kb_inv_norm = rsqrtf(kb_norm_sq + 1e-6f);
                float k_normed = k_blend * kb_inv_norm;
                float eta_k = (1.02f * g_kv_s) / (g_kv_s + 0.02f);
                float k_new = k_old + eta_k * (k_normed - k_old);

                float tau_p = 0.5f * (a_t * gam_val) * u_val;
                float inv = 1.0f / (1.0f + tau_p * tau_p);
                float ca = (1.0f - tau_p * tau_p) * inv;
                float sa = 2.0f * tau_p * inv;
                float vp_sh = __shfl_xor_sync(0xffffffffu, v_old, 1);
                float v_rot = is_odd ? (sa * vp_sh + ca * v_old) : (ca * v_old - sa * vp_sh);
                float v_new = (1.0f - g_kv_s) * v_rot + g_kv_s * vt_val;

                float dot_q = warp_sum32(qt_val * k_new);
                if (lane == 0) {
                    float zr_val = z_read_per_step ? __ldg(&z_read[bt_idx * 8 + warp]) : __ldg(&z_read[h * 8 + warp]);
                    F.kv_s8_a[warp] = dot_q * temp_r + zr_val;
                }
                __syncthreads();
                if (tid == 0) softmax8_inplace(F.kv_s8_a, F.kv_s8_b); // kv_s8_b = p_read
                __syncthreads();

                float p_s = F.kv_s8_b[warp];
                F.u.m.scr_x[warp][lane] = p_s * v_new;
                __syncthreads();

                float* v_kv_smem = &F.lam_A[0][0];
                float* v0_eff_smem = &F.lam_A[4][0];
                if (tid < 32) {
                    float vr = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) vr += F.u.m.scr_x[j][tid];
                    v_kv_smem[tid] = vr;
                }
                __syncthreads();

                {
                    float vr_l = v_kv_smem[lane];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int d = warp * 4 + i;
                        float acc = warp_sum32(__ldg(&W_kv2lie_h[d * 32 + lane]) * vr_l);
                        if (lane == 0) v0_eff_smem[d] = v0_seq[bt_idx * 32 + d] + acc;
                    }
                }

                // ---- Step B: Part A Phase 2 Backward (Monoid + Midpoint XAttn) ----
                if (tid < 8) {
                    F.r_t[tid] = route_lie[bt_idx * 8 + tid];
                    float add_mu = local_tape[ls].cont ? local_tape[ls].delta[tid] : 0.0f;
                    F.mu_post[tid] = f_p * snap_p->mu[tid] + add_mu;
                    F.d_mu_post[tid] = 0.0f;
                }
                __syncthreads();
                if (tid < 64) {
                    int sl = tid >> 3, k = tid & 7;
                    float add_el = local_tape[ls].cont ? (F.r_t[sl] * local_tape[ls].delta[k]) : 0.0f;
                    F.el_post[sl][k] = f_p * snap_p->el[sl][k] + add_el;
                }

                if (tid < 32) {
                    F.u.m.d_x[0][tid] = d_v_hat_seq[bt_idx * 32 + tid] + F.d_v_prev[tid];
                    F.d_v_prev[tid] = 0.0f;
                }
                {
                    int d = tid >> 3, c = tid & 7;
                    F.u.m.d_x[1 + c][d] = F.d_jac_prev[d][c];
                    F.d_jac_prev[d][c] = 0.0f;
                }
                if (tid == 0) {
                    F.d_a_tmp = 0.0f;
                    F.d_a_step_acc = 0.0f;
                }
                {
                    float pak = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < MAX_R_OPS; ++r) {
                        if (r < r_ops) pak = fmaf(F.s_aw[r], anc_reg[r], pak);
                    }
                    F.s_p_anc[warp][lane] = pak;

                    float pcb = 0.0f;
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) pcb = fmaf(F.s_pi_m[m], pkm_reg[m], pcb);
                    F.s_p_cb[warp][lane] = pcb;

                    F.s_dp_anc[warp][lane] = 0.0f;
                    F.s_dp_cb[warp][lane] = 0.0f;

                    if (tid < 64) {
                        int k_idx = tid >> 3;
                        int l_idx = tid & 7;
                        float ph_v = 0.0f;
                        float ps_v = 0.0f;
                        #pragma unroll
                        for (int r = 0; r < MAX_R_OPS; ++r) {
                            if (r < r_ops) {
                                int idx_rk = r * 64 + tid;
                                ph_v = fmaf(F.s_phi_mix[r], F.s_phi_mat[idx_rk], ph_v);
                                ps_v = fmaf(F.s_psi_mix[r], F.s_psi_mat[idx_rk], ps_v);
                            }
                        }
                        if (k_idx == l_idx) ph_v += F.s_alpha[k_idx];
                        F.s_phi_t[tid] = ph_v;
                        F.s_psi_t[tid] = ps_v;
                        F.s_dphi_t[tid] = 0.0f;
                        F.s_dpsi_t[tid] = 0.0f;
                    }
                }
                __syncthreads();

                if (warp == 0) {
                    monoid_bwd_phase3_v137_1(
                        bt_idx, a_t, F.mu_post, F.el_post, v0_eff_smem,
                        erase_logit, c_cb,
                        torus_h, root_z_h, root_w_h, w_q_h, w_k_h, w_v_h, gamma_attn_h,
                        F, d_erase_logit, d_c_cb,
                        d_torus_bh, d_B_schur_bh, d_wq_bh, d_wk_bh, d_wv_bh,
                        F.d_mu_post, F.d_a_tmp, lane
                    );
                }
                __syncthreads();

                // ---- Step B2: In-Kernel 4-Bank & Mixture Grads + Step C Serial Coupling Backward ----
                {
                    if (tid < 8) {
                        d_alpha[bt_idx * 8 + tid] = F.s_dphi_t[tid * 8 + tid];
                    }
                    #pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        int r = pass * 8 + warp;
                        double phi_m0 = (r < r_ops) ? (double)F.s_phi_mat[r * 64 + lane] : 0.0;
                        double phi_m1 = (r < r_ops) ? (double)F.s_phi_mat[r * 64 + lane + 32] : 0.0;
                        double dpm_part = (double)F.s_dphi_t[lane] * phi_m0 + (double)F.s_dphi_t[lane + 32] * phi_m1;
                        double dpm_sum = warp_sum32_d(dpm_part);
                        if (r < r_ops && lane == 0) d_phi_mix[bt_idx * r_ops + r] = (float)dpm_sum;

                        double psi_m0 = (r < r_ops) ? (double)F.s_psi_mat[r * 64 + lane] : 0.0;
                        double psi_m1 = (r < r_ops) ? (double)F.s_psi_mat[r * 64 + lane + 32] : 0.0;
                        double dps_part = (double)F.s_dpsi_t[lane] * psi_m0 + (double)F.s_dpsi_t[lane + 32] * psi_m1;
                        double dps_sum = warp_sum32_d(dps_part);
                        if (r < r_ops && lane == 0) d_psi_mix[bt_idx * r_ops + r] = (float)dps_sum;
                    }

                    int r0 = tid >> 6;
                    int kl0 = tid & 63;
                    int r1 = r0 + 4;
                    int r2 = r0 + 8;
                    double dphi_kl = (double)F.s_dphi_t[kl0];
                    double dpsi_kl = (double)F.s_dpsi_t[kl0];
                    d_phi_mat_acc[0] = fma((double)F.s_phi_mix[r0], dphi_kl, d_phi_mat_acc[0]);
                    d_phi_mat_acc[1] = fma((double)F.s_phi_mix[r1], dphi_kl, d_phi_mat_acc[1]);
                    d_psi_mat_acc[0] = fma((double)F.s_psi_mix[r0], dpsi_kl, d_psi_mat_acc[0]);
                    d_psi_mat_acc[1] = fma((double)F.s_psi_mix[r1], dpsi_kl, d_psi_mat_acc[1]);
                    if (r2 < r_ops) {
                        d_phi_mat_acc[2] = fma((double)F.s_phi_mix[r2], dphi_kl, d_phi_mat_acc[2]);
                        d_psi_mat_acc[2] = fma((double)F.s_psi_mix[r2], dpsi_kl, d_psi_mat_acc[2]);
                    }

                    double dpa = (double)F.s_dp_anc[warp][lane];
                    #pragma unroll
                    for (int r = 0; r < MAX_R_OPS; ++r) {
                        double cur_anc = (double)anc_reg[r];
                        double saw_w = warp_sum32_d(dpa * cur_anc);
                        if (r < r_ops) {
                            d_anc_acc[r] = fma((double)F.s_aw[r], dpa, d_anc_acc[r]);
                            if (lane == 0) F.s_red[warp][r] = (float)saw_w;
                        }
                    }
                    double dpc = (double)F.s_dp_cb[warp][lane];
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        d_pkm_acc[m] = fma((double)F.s_pi_m[m], dpc, d_pkm_acc[m]);
                        double spim_w = warp_sum32_d(dpc * (double)pkm_reg[m]);
                        if (lane == 0) F.s_red[warp][MAX_R_OPS + m] = (float)spim_w;
                    }
                }
                {
                    float* dv_kv_smem = &F.lam_B[0][0];
                    if (tid < 32) {
                        d_v0_seq[bt_idx * 32 + tid] += F.u.m.d_x[0][tid];
                        float dvk = d_v_kv_seq[bt_idx * 32 + tid];
                        #pragma unroll
                        for (int d = 0; d < 32; ++d) {
                            dvk = fmaf(__ldg(&W_kv2lie_h[d * 32 + tid]), F.u.m.d_x[0][d], dvk);
                        }
                        dv_kv_smem[tid] = dvk;
                    }
                    double vkv_l = (double)v_kv_smem[lane];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int d = warp * 4 + i;
                        d_W_kv2lie_bh[d * 32 + lane] += (double)F.u.m.d_x[0][d] * vkv_l;
                    }
                }
                __syncthreads();
                if (tid < r_ops) {
                    float tot_aw = 0.0f;
                    #pragma unroll
                    for (int sw = 0; sw < 8; ++sw) tot_aw += F.s_red[sw][tid];
                    d_aw[bt_idx * r_ops + tid] = tot_aw;
                }
                if (tid >= 32 && tid < 36) {
                    int m_idx = tid - 32;
                    float tot_pim = 0.0f;
                    #pragma unroll
                    for (int sw = 0; sw < 8; ++sw) tot_pim += F.s_red[sw][MAX_R_OPS + m_idx];
                    d_pi_m[bt_idx * 4 + m_idx] = tot_pim;
                }

                // ---- Step D: Part B + VIP + Occupancy Backward (reads dv_kv_tot from F.lam_B[0..3]) ----
                {
                    float dvr = F.lam_B[lane >> 3][lane & 7];
                    float d_p_s = warp_sum32(dvr * v_new);
                    if (lane == 0) F.kv_s8_a[warp] = d_p_s;
                    __syncthreads();

                    if (tid == 0) {
                        float sum_dp = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) sum_dp += F.kv_s8_b[j] * F.kv_s8_a[j];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) F.kv_s8_b[j] = F.kv_s8_b[j] * (F.kv_s8_a[j] - sum_dp);
                    }
                    __syncthreads();

                    if (tid >= 32 && tid < 40) {
                        int sl = tid - 32;
                        float dzr = F.kv_s8_b[sl];
                        if (z_read_per_step) d_z_read_out[bt_idx * 8 + sl] += dzr;
                        else F.d_z_read_loc[sl] += dzr;
                    }

                    // V_new & V_rot bwd
                    float d_v_new = dV_reg + p_s * dvr;
                    float d_g_from_V = warp_sum32(d_v_new * (vt_val - v_rot));
                    F.u.m.scr_x[warp][lane] = g_kv_s * d_v_new;

                    float d_v_rot = (1.0f - g_kv_s) * d_v_new;
                    float dvrp = __shfl_xor_sync(0xffffffffu, d_v_rot, 1);
                    dV_reg = is_odd ? (-sa * dvrp + ca * d_v_rot) : (ca * d_v_rot + sa * dvrp);

                    float vrot_o = __shfl_xor_sync(0xffffffffu, v_rot, 1);
                    float dvr_o = __shfl_xor_sync(0xffffffffu, d_v_rot, 1);
                    if (is_odd == 0) {
                        F.u.m.d_x[warp][p] = (2.0f * inv) * (-d_v_rot * vrot_o + dvr_o * v_rot);
                    }
                    __syncthreads();

                    if (tid < 32) {
                        float dvt_acc = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) dvt_acc += F.u.m.scr_x[j][tid];
                        d_v_t[bt_idx * 32 + tid] += dvt_acc;
                    }
                    if (warp == 1) {
                        float d_tau_sum = 0.0f;
                        float u_p = (lane < 16) ? (u_per_step ? __ldg(&u_slot[bt_idx * 16 + lane]) : __ldg(&u_slot[h * 16 + lane])) : 0.0f;
                        if (lane < 16) {
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) d_tau_sum += F.u.m.d_x[j][lane];
                            float du_val = 0.5f * a_t * gam_val * d_tau_sum;
                            if (u_per_step) d_u_out[bt_idx * 16 + lane] += du_val;
                            else F.d_u_loc[lane] += du_val;
                        }
                        float da_rot = warp_sum32((lane < 16) ? (0.5f * gam_val * u_p * d_tau_sum) : 0.0f);
                        float dgam_rot = warp_sum32((lane < 16) ? (0.5f * a_t * u_p * d_tau_sum) : 0.0f);
                        if (lane == 0) {
                            F.d_a_step_acc += da_rot;
                            if (gamma_per_step) d_gamma_t_out[bt_idx] += dgam_rot;
                            else F.d_gam_t_loc += dgam_rot;
                        }
                    }

                    // K_new, K_normed, K_blend & occ_t bwd
                    float d_logit_r_s = F.kv_s8_b[warp] * temp_r;
                    float d_k_new = dK_reg + ((lane < 16) ? (d_logit_r_s * qt_val) : 0.0f);
                    float denom_eta = g_kv_s + 0.02f;
                    float d_eta_dg = 0.0204f / (denom_eta * denom_eta);
                    float d_g_from_K = d_eta_dg * warp_sum32((lane < 16) ? (d_k_new * (k_normed - k_old)) : 0.0f);
                    float d_k_normed = eta_k * d_k_new;
                    float dot_kn = warp_sum32((lane < 16) ? (d_k_normed * k_normed) : 0.0f);
                    float d_k_blend = (lane < 16) ? (kb_inv_norm * (d_k_normed - dot_kn * k_normed)) : 0.0f;
                    float d_g_from_Kb = warp_sum32((lane < 16) ? (d_k_blend * (k_unit - k_old)) : 0.0f);
                    float d_k_old_part = (1.0f - eta_k) * d_k_new + (1.0f - g_kv_s) * d_k_blend;

                    float sig_turn = dev_sigmoid(__ldg(&z_turn[bt_idx]));
                    float delta_turn = 0.25f * sig_turn;
                    float m_occ = 1.0f - 0.85f * occ_old;
                    float turn_s = a_t * delta_turn * (1.0f - r_s) * m_occ;
                    float o_tilde_s = (1.0f - turn_s) * occ_old;
                    float d_occ_t = F.d_occ[warp];
                    float d_g_from_occ = (1.0f - o_tilde_s) * d_occ_t;
                    float d_o_tilde = (1.0f - g_kv_s) * d_occ_t;
                    float d_turn_s = -occ_old * d_o_tilde;
                    float d_occ_ret = (1.0f - turn_s) * d_o_tilde - 0.85f * a_t * delta_turn * (1.0f - r_s) * d_turn_s;
                    float d_r_from_occ = -a_t * delta_turn * m_occ * d_turn_s;

                    float d_g_kv_s = d_g_from_V + d_g_from_K + d_g_from_Kb + d_g_from_occ;
                    if (lane == 0) F.kv_s8_a[warp] = d_g_kv_s;
                    __syncthreads();

                    if (lane < 16) {
                        F.u.m.scr_x[warp][lane] = d_logit_r_s * k_new;
                        F.u.m.d_x[warp][lane] = g_kv_s * d_k_blend;
                    }
                    if (lane == 0) F.kv_s8_b[warp] = a_t * d_g_kv_s + d_r_from_occ;
                    __syncthreads();

                    if (tid < 16) {
                        float dqt_acc = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) dqt_acc += F.u.m.scr_x[j][tid];
                        d_q_t[bt_idx * 16 + tid] += dqt_acc;
                    }
                    if (tid >= 32 && tid < 48) {
                        int p_idx = tid - 32;
                        float dku_acc = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) dku_acc += F.u.m.d_x[j][p_idx];
                        F.kv_s16[p_idx] = dku_acc;
                    }
                    if (tid == 64) {
                        float da_w = 0.0f, sum_dr = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float rj_v = F.kv_s8_c[j];
                            float dgj = F.kv_s8_a[j];
                            da_w += rj_v * dgj;
                            sum_dr += rj_v * F.kv_s8_b[j];
                        }
                        float r_bar = r_bar_step;
                        F.d_b_bar_loc += -r_bar * sum_dr;

                        float dkap_add = 0.0f;
                        float dphi_w = 0.0f;
                        float dgvip_add = 0.0f;
                        float dl_sum = r_bar * sum_dr;
                        float d_dturn_add = 0.0f;
                        float da_turn_add = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float rj_v = F.kv_s8_c[j];
                            float occ_j = f_p * snap_p->occ[j];
                            float docc_j = F.d_occ[j];
                            float dlw = rj_v * (F.kv_s8_b[j] - sum_dr); // d_l_s[j]
                            F.kv_s8_a[j] = dlw;
                            float ang = phi_new - PI_OVER_4 * (float)j;
                            dkap_add += dlw * cosf(ang);
                            dphi_w += dlw * (-kappa_ptr_h * sinf(ang));
                            dgvip_add += dlw * (-occ_j);

                            float m_j = 1.0f - 0.85f * occ_j;
                            float g_j = a_t * rj_v;
                            float d_otilde_j = (1.0f - g_j) * docc_j;
                            float d_turn_j = -occ_j * d_otilde_j;
                            d_dturn_add += d_turn_j * a_t * (1.0f - rj_v) * m_j;
                            da_turn_add += d_turn_j * delta_turn * (1.0f - rj_v) * m_j;
                        }
                        F.d_kappa_ptr_loc += dkap_add;
                        F.d_theta_vip_loc += dgvip_add * dev_sigmoid(theta_vip_h);
                        F.d_eta_vip_loc += dl_sum * (2.0f * sig_vip - 1.0f);
                        d_z_vip[bt_idx] += dl_sum * (2.0f * eta_vip_h) * sig_vip * (1.0f - sig_vip);
                        d_z_turn[bt_idx] += d_dturn_add * delta_turn * (1.0f - sig_turn);
                        float d_phi_new = dphi_reg + dphi_w;
                        da_w += d_phi_new * PI_OVER_4 * rho_h;
                        F.d_rho_loc += d_phi_new * PI_OVER_4 * a_t;
                        dphi_reg = d_phi_new;
                        F.d_a_step_acc += da_w + da_turn_add;
                    }
                    __syncthreads();

                    if (lane == 0) {
                        F.d_occ[warp] = d_occ_ret - gamma_vip_h * F.kv_s8_a[warp];
                    }
                    if (warp == 0) {
                        float dku_l = (lane < 16) ? F.kv_s16[lane] : 0.0f;
                        float dot_ku = warp_sum32(k_unit * dku_l);
                        float dkt_c = (lane < 16) ? (k_inv_norm * (dku_l - dot_ku * k_unit)) : 0.0f;
                        float dkt_c_mean = warp_sum32(dkt_c) * 0.0625f;
                        if (lane < 16) {
                            d_k_t[bt_idx * 16 + lane] += (dkt_c - dkt_c_mean);
                        }
                    }
                    if (tid >= 32 && tid < 40) {
                        int sl = tid - 32;
                        float dz = F.kv_s8_a[sl];
                        if (z_per_step) d_z_out[bt_idx * 8 + sl] += dz;
                        else F.d_z_loc[sl] += dz;
                    }
                    if (lane < 16) {
                        dK_reg = d_k_old_part;
                    }
                    __syncthreads();
                }

                // ---- Step E: Part A Readout + Phase 1 Backward ----
                if (tid < 8) {
                    F.d_mu[tid] += F.d_mu_post[tid] + d_mu_read_seq[bt_idx * 8 + tid];
                    F.d_lam[sym_idx(tid, tid)] += d_lam_diag_read_seq[bt_idx * 8 + tid];
                }
                __syncthreads();

                if (local_tape[ls].cont) {
                    if (tid == 0) F.d_a_tmp = 0.0f;

                    if (tid < 8) {
                        int k = tid;
                        double dd = (double)F.d_mu[k];
                        #pragma unroll
                        for (int sl = 0; sl < 8; ++sl) dd = fma((double)F.r_t[sl], (double)F.d_el[sl][k], dd);
                        F.vec_a[k] = (float)dd;
                    }
                    if (tid >= 32 && tid < 40) {
                        int sl = tid - 32;
                        double dr_l = 0.0;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) dr_l = fma((double)F.d_el[sl][k], (double)local_tape[ls].delta[k], dr_l);
                        d_route_lie[bt_idx * 8 + sl] = (float)dr_l;
                    }
                    if (tid < 64) {
                        int r = tid >> 3, c = tid & 7;
                        int si = sym_idx(r, c);
                        double mult = (r == c) ? 1.0 : 0.5;
                        F.lam_B[r][c] = (float)(mult * (double)F.d_lam[si]);
                        float lu = local_tape[ls].lam_upd[si];
                        F.u.p1.lam_P[r][c] = (float)((double)lu + ((r == c) ? (double)damping : 0.0));
                    }
                    __syncthreads();

                    if (warp == 0) {
                        warp_chol8(F.u.p1.lam_P, F.u.p1.lam_L, lane);
                        warp_chol8_solve_vec(F.u.p1.lam_L, F.vec_a, F.vec_b, lane);
                    }
                    __syncthreads();

                    if (tid < 64) {
                        int r = tid >> 3, c = tid & 7;
                        double dH = -0.5 * ((double)F.vec_b[r] * (double)local_tape[ls].delta[c] + (double)local_tape[ls].delta[r] * (double)F.vec_b[c]);
                        F.u.p1.lam_D[r][c] = (float)((double)F.lam_B[r][c] + dH);
                    }
                    __syncthreads();

                    if (warp == 0) {
                        double da_l = 0.0;
                        if (lane < 8) {
                            double s_jtr = 0.0;
                            for (int d = 0; d < 32; ++d) s_jtr = fma((double)local_tape[ls].jac_prev_in[d][lane], (double)v_seq[bt_idx * 32 + d] - (double)local_tape[ls].v_prev_in[d], s_jtr);
                            da_l += (double)F.vec_b[lane] * s_jtr;
                        }
                        double da_jtj = 0.0;
                        for (int r = 0; r < 8; ++r) {
                            for (int c = 0; c < 8; ++c) {
                                double jp = (double)local_tape[ls].jac_prev_in[lane][r] * (double)local_tape[ls].jac_prev_in[lane][c];
                                da_jtj = fma((double)F.u.p1.lam_D[r][c], jp, da_jtj);
                            }
                        }
                        double da_s = warp_sum32_d(((lane < 8) ? da_l : 0.0) + da_jtj);
                        if (lane == 0) F.d_a_tmp += (float)da_s;
                    }
                    if (tid < 32) {
                        double derr = 0.0;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) derr = fma((double)local_tape[ls].jac_prev_in[tid][k], (double)F.vec_b[k], derr);
                        derr *= (double)a_t;
                        d_v_seq[bt_idx * 32 + tid] = (float)((double)d_v_seq[bt_idx * 32 + tid] + derr);
                        F.d_v_prev[tid] = (float)((double)F.d_v_prev[tid] - derr);
                    }
                    {
                        int d = tid >> 3, k = tid & 7;
                        double err_d = (double)v_seq[bt_idx * 32 + d] - (double)local_tape[ls].v_prev_in[d];
                        double dj = (double)a_t * err_d * (double)F.vec_b[k];
                        double acc = 0.0;
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) acc = fma((double)local_tape[ls].jac_prev_in[d][l], (double)F.u.p1.lam_D[l][k], acc);
                        F.d_jac_prev[d][k] = (float)((double)F.d_jac_prev[d][k] + dj + 2.0 * (double)a_t * acc);
                    }
                    if (tid < 36) {
                        int r, c; sym_rc(tid, r, c);
                        F.u.r.rep.lam[tid] = fp2 * snap_p->lam[tid] + ((r == c) ? (one_m_fp2 * 0.35f) : 0.0f);
                    }
                    __syncthreads();

                    if (warp == 0) {
                        warp_congruent_a_bwd(
                            F.u.r.rep.lam, F.u.p1.lam_D, theta_q_h, a_t, lambda_eq,
                            F.lam_B, F.d_theta_q_loc, F.d_a_tmp, lane
                        );
                    }
                    __syncthreads();
                    if (tid == 0) F.d_a_step_acc += F.d_a_tmp;
                    if (tid < 36) {
                        int r, c; sym_rc(tid, r, c);
                        float mult = (r == c) ? 1.0f : 2.0f;
                        F.d_lam[tid] = mult * F.lam_B[r][c];
                    }
                    __syncthreads();
                }

                // ---- Step F: Rational Micro-Leak & Fire-Marshal Door Backpressure Backward ----
                if (tid < 8) {
                    float da_tot = F.d_a_step_acc;
                    float denom = a_raw + 0.05f;
                    float da_raw = da_tot * (1.05f * a_raw * (a_raw + 0.10f) / (denom * denom));
                    if (has_a_raw_override) {
                        if (tid == 0) d_a_raw_override[bt_idx] += da_raw;
                    } else {
                        float d_ua = da_raw * (2.0f * a_raw * (1.0f - sig_ua));
                        float sig_P = dev_sigmoid(O_prev - C_h);
                        F.d_occ[tid] += (-d_ua) * kappa_m_h * sig_P;
                        if (tid == 0) {
                            d_z_patron[bt_idx] += d_ua;
                            F.d_b_open_loc += d_ua;
                            float lp_P = log1pf(expf(O_prev - C_h));
                            F.d_theta_kappa_loc += (-d_ua) * lp_P * dev_sigmoid(theta_kappa_h);
                            float sig_C = dev_sigmoid(theta_C_h);
                            F.d_theta_C_loc += (d_ua * kappa_m_h * sig_P) * 8.0f * sig_C * (1.0f - sig_C);
                        }
                    }
                }
                __syncthreads();

                // Bottom-of-valid-step exact reverse-mode adjoints for rho_persist fade
                dV_reg = f_p * dV_reg;
                if (tid < 8) {
                    F.d_occ[tid] = f_p * F.d_occ[tid];
                    F.d_mu[tid] = f_p * F.d_mu[tid];
                }
                if (tid < 64) {
                    int r = tid >> 3, c = tid & 7;
                    F.d_el[r][c] = f_p * F.d_el[r][c];
                }
                if (tid < 36) {
                    F.d_lam[tid] = fp2 * F.d_lam[tid];
                }
                {
                    float d_k_nrm = (lane < 16) ? (alpha_p * dK_reg) : 0.0f;
                    float dot_k_nrm = warp_sum32(k_nrm_fade * d_k_nrm);
                    float d_k_mix = (lane < 16) ? (km_fade_inv_r * (d_k_nrm - dot_k_nrm * k_nrm_fade)) : 0.0f;
                    if (lane < 16) {
                        d_k_anchor_reg += alpha_p * d_k_mix;
                        dK_reg = f_p * dK_reg + f_p * d_k_mix;
                    }
                }
                __syncthreads();
            }
        }
    }

    if (has_init_state) {
        if (tid < 64) {
            int r = tid >> 3, c = tid & 7;
            d_el_0[bh * 64 + tid] = F.d_el[r][c];
            int si = sym_idx(r, c);
            d_lam_0[bh * 64 + tid] = (r == c) ? F.d_lam[si] : (0.5f * F.d_lam[si]);
        }
        if (tid < 8) d_mu_0[bh * 8 + tid] = F.d_mu[tid];
        if (tid < 32) d_v_prev_0[bh * 32 + tid] = F.d_v_prev[tid];
        d_jac_prev_0[bh * 256 + tid] = F.d_jac_prev[tid >> 3][tid & 7];
    }

    if (has_phi0 && tid == 64) d_phi_0[bh] = dphi_reg;
    if (has_occ0 && tid < 8) d_occ_0[bh * 8 + tid] = F.d_occ[tid];
    if (lane < 16) {
        if (has_k_anchor) {
            d_K_mem_0[bh * 128 + warp * 16 + lane] = dK_reg;
            d_K_anchor[bh * 128 + warp * 16 + lane] = d_k_anchor_reg;
        } else {
            d_K_mem_0[bh * 128 + warp * 16 + lane] = dK_reg + d_k_anchor_reg;
        }
    }
    d_V_mem_0[bh * 256 + warp * 32 + lane] = dV_reg;

    if (!z_per_step && tid < 8) d_z_out[bh * 8 + tid] = F.d_z_loc[tid];
    if (!z_read_per_step && tid < 8) d_z_read_out[bh * 8 + tid] = F.d_z_read_loc[tid];
    if (!u_per_step && tid < 16) d_u_out[bh * 16 + tid] = F.d_u_loc[tid];
    if (!gamma_per_step && tid == 0) d_gamma_t_out[bh] = F.d_gam_t_loc;

    if (tid < 8) d_theta_q_per_bh[bh * 8 + tid] = F.d_theta_q_loc[tid];
    #pragma unroll
    for (int r = 0; r < MAX_R_OPS; ++r) {
        if (r < r_ops) {
            d_anchor_bank_bh[bh * (r_ops * 256) + r * 256 + tid] = (float)d_anc_acc[r];
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        d_P_km_bh[bh * 1024 + m * 256 + tid] = (float)d_pkm_acc[m];
    }
    d_phi_mat_bh[bh * mat_elems + tid] = (float)d_phi_mat_acc[0];
    d_phi_mat_bh[bh * mat_elems + 256 + tid] = (float)d_phi_mat_acc[1];
    d_psi_mat_bh[bh * mat_elems + tid] = (float)d_psi_mat_acc[0];
    d_psi_mat_bh[bh * mat_elems + 256 + tid] = (float)d_psi_mat_acc[1];
    if (512 + tid < mat_elems) {
        d_phi_mat_bh[bh * mat_elems + 512 + tid] = (float)d_phi_mat_acc[2];
        d_psi_mat_bh[bh * mat_elems + 512 + tid] = (float)d_psi_mat_acc[2];
    }
    if (tid == 0) {
        d_gamma_per_bh[bh] = F.d_gamma_attn_loc;
        d_theta_rho_per_bh[bh] = (float)((double)F.d_rho_loc * (double)rho_h * (1.0 - (double)rho_h));
        d_kappa_ptr_per_bh[bh] = F.d_kappa_ptr_loc;
        d_theta_C_per_bh[bh] = F.d_theta_C_loc;
        d_theta_kappa_per_bh[bh] = F.d_theta_kappa_loc;
        d_theta_vip_per_bh[bh] = F.d_theta_vip_loc;
        d_eta_vip_per_bh[bh] = F.d_eta_vip_loc;
        d_b_bar_per_bh[bh] = F.d_b_bar_loc;
        d_b_open_per_bh[bh] = F.d_b_open_loc;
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
    _chk(lib.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"persistent_cabinet_v137_1.cu", 0, None, None))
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

int get_func_static_smem(int64_t fn_ptr) {
    int val = 0;
    chk_cu(cuFuncGetAttribute(
        &val,
        CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
        reinterpret_cast<CUfunction>(fn_ptr)
    ), "cuFuncGetAttribute(SHARED_SIZE_BYTES)");
    return val;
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
        name="imm_persistent_cabinet_v137_1_ext",
        cpp_sources=[cpp_src],
        functions=[
            "load_cubin_module",
            "get_kernel_func",
            "set_func_max_smem",
            "get_func_static_smem",
            "launch_kernel_raw",
        ],
        extra_include_paths=[inc_path],
        extra_ldflags=["-lcuda"],
        with_cuda=False,
    )
    return _CPP_EXT


def _get_kernels(dev: torch.device) -> tuple[Any, dict[str, int]]:
    maj, min_ = torch.cuda.get_device_capability(dev)
    arch = f"sm_{maj}{min_}"
    dev_idx = 0 if dev.index is None else int(dev.index)
    hsh = hashlib.sha256(_CUDA_V137_1_SRC.encode("utf-8")).hexdigest()[:16]
    key = (arch, dev_idx, hsh)
    if key in _MOD_CACHE:
        return _get_cpp_ext(), _MOD_CACHE[key]

    _ = torch.empty(1, device=dev)
    ext = _get_cpp_ext()
    cubin = _compile_cubin_nvrtc(_CUDA_V137_1_SRC, arch)
    with torch.cuda.device(dev):
        mod_ptr = ext.load_cubin_module(cubin)
        names = [
            "cabinet_v137_1_fwd_kernel",
            "cabinet_v137_1_bwd_kernel",
        ]
        fns = {nm: ext.get_kernel_func(mod_ptr, nm) for nm in names}
        ext.set_func_max_smem(fns["cabinet_v137_1_bwd_kernel"], 65536)
    _MOD_CACHE[key] = fns
    return ext, fns


def cabinet_v137_1_bwd_smem_bytes(ckpt_stride: int) -> int:
    """Compute exact dynamic shared memory bytes for cabinet_v137_1_bwd_kernel."""
    fixed_bytes = 21968  # sizeof(BwdFixedV137_1)
    n_sub = (ckpt_stride + 3) // 4
    n_sub_rem = (n_sub - 1) if n_sub > 1 else 0
    sub_stride = 3184   # sizeof(StateCkptV133)
    snap_stride = 2016  # sizeof(LocalSnapV133)
    tape_bytes = 4 * 1344
    return fixed_bytes + n_sub_rem * sub_stride + 3 * snap_stride + tape_bytes


def get_kernel_smem_attrs_v137_1(dev: torch.device | None = None) -> dict[str, int]:
    """Return driver-reported static SMEM bytes and dynamic SMEM bytes at C=8, 16."""
    if dev is None:
        dev = torch.device("cuda:0")
    ext, fns = _get_kernels(dev)
    with torch.cuda.device(dev):
        fwd_static = int(ext.get_func_static_smem(fns["cabinet_v137_1_fwd_kernel"]))
        bwd_static = int(ext.get_func_static_smem(fns["cabinet_v137_1_bwd_kernel"]))
    return {
        "fwd_static_smem_bytes": fwd_static,
        "bwd_static_smem_bytes": bwd_static,
        "bwd_dynamic_smem_c8": cabinet_v137_1_bwd_smem_bytes(8),
        "bwd_dynamic_smem_c16": cabinet_v137_1_bwd_smem_bytes(16),
    }


# ==============================================================================
# Fused Op: PersistentCabinetV137_1Autograd
# ==============================================================================


class PersistentCabinetV137_1Autograd(torch.autograd.Function):
    """Segment-checkpointed 8-warp multi-head IEEE FP32 Forward + Backward v1.37.1.1 op (4-bank 5D-free fusion)."""

    @staticmethod
    def forward(
        ctx: Any,
        v_seq: torch.Tensor,
        v0_seq: torch.Tensor,
        erase_logit: torch.Tensor,
        aw: torch.Tensor,
        c_cb: torch.Tensor,
        pi_m: torch.Tensor,
        alpha: torch.Tensor,
        phi_mix: torch.Tensor,
        psi_mix: torch.Tensor,
        route_lie: torch.Tensor,
        z_patron: torch.Tensor,
        z_vip: torch.Tensor,
        z_turn: torch.Tensor,
        theta_C: torch.Tensor,
        theta_kappa: torch.Tensor,
        theta_vip: torch.Tensor,
        eta_vip: torch.Tensor,
        b_bar: torch.Tensor,
        b_open: torch.Tensor,
        k_t: torch.Tensor,
        q_t: torch.Tensor,
        v_t: torch.Tensor,
        z_slot: torch.Tensor,
        z_read: torch.Tensor,
        theta_rho: torch.Tensor,
        kappa_ptr: torch.Tensor,
        gamma_t: torch.Tensor,
        u_slot: torch.Tensor,
        W_kv2lie: torch.Tensor,
        K_mem_0: torch.Tensor,
        V_mem_0: torch.Tensor,
        phi_0: torch.Tensor | None,
        occ_0: torch.Tensor | None,
        a_raw_override: torch.Tensor | None,
        valid_blk: torch.Tensor,
        torus_theta: torch.Tensor,
        g_roots: torch.Tensor,
        w_xattn_q: torch.Tensor,
        w_xattn_k: torch.Tensor,
        w_xattn_v: torch.Tensor,
        gamma_attn: torch.Tensor,
        theta_q: torch.Tensor,
        anchor_bank: torch.Tensor,
        P_km: torch.Tensor,
        phi_mat: torch.Tensor,
        psi_mat: torch.Tensor,
        el_0: torch.Tensor | None,
        mu_0: torch.Tensor | None,
        lam_0: torch.Tensor | None,
        v_prev_0: torch.Tensor | None,
        jac_prev_0: torch.Tensor | None,
        started_0: torch.Tensor | None,
        K_anchor: torch.Tensor | None,
        gamma_prior: float,
        lambda_eq: float,
        damping: float,
        temp_r: float,
        rho_persist: float,
        ckpt_stride: int,
        allow_ckpt: bool,
    ) -> tuple[torch.Tensor, ...]:
        enforce_strict_fp32()
        assert ckpt_stride in (8, 16, 32), f"ckpt_stride must be 8, 16, or 32; got {ckpt_stride}"
        assert 0.0 < float(rho_persist) <= 1.0, f"rho_persist must be in (0, 1], got {rho_persist}"
        assert v_seq.dim() == 4, f"Expected [B, H_cab, T, 32], got {tuple(v_seq.shape)}"
        dev = v_seq.device
        b, h_cab, t_len, _ = v_seq.shape
        r_ops = int(aw.shape[-1])
        assert r_ops in (8, 10), f"r_ops must be 8 or 10; got {r_ops}"
        assert tuple(aw.shape) == (b, h_cab, t_len, r_ops), f"aw shape mismatch: {tuple(aw.shape)}"
        assert tuple(phi_mix.shape) == (b, h_cab, t_len, r_ops), f"phi_mix shape mismatch: {tuple(phi_mix.shape)}"
        assert tuple(psi_mix.shape) == (b, h_cab, t_len, r_ops), f"psi_mix shape mismatch: {tuple(psi_mix.shape)}"
        assert tuple(anchor_bank.shape) == (h_cab, r_ops, K_STAGES, D_STATE), (
            f"anchor_bank shape mismatch: {tuple(anchor_bank.shape)}"
        )
        assert tuple(phi_mat.shape) == (h_cab, r_ops, K_STAGES, K_STAGES), (
            f"phi_mat shape mismatch: {tuple(phi_mat.shape)}"
        )
        assert tuple(psi_mat.shape) == (h_cab, r_ops, K_STAGES, K_STAGES), (
            f"psi_mat shape mismatch: {tuple(psi_mat.shape)}"
        )
        bh = b * h_cab
        num_chunks = ((t_len + ckpt_stride - 1) // ckpt_stride) if t_len > 0 else 1

        v_seq_c = v_seq.contiguous()
        v0_seq_c = v0_seq.contiguous()
        el_c = erase_logit.contiguous()
        aw_c = aw.contiguous()
        ccb_c = c_cb.contiguous()
        pim_c = pi_m.contiguous()
        alpha_c = alpha.contiguous()
        phimix_c = phi_mix.contiguous()
        psimix_c = psi_mix.contiguous()
        route_c = route_lie.contiguous()
        zp_c = z_patron.reshape(b, h_cab, t_len).contiguous()
        zv_c = z_vip.reshape(b, h_cab, t_len).contiguous()
        zt_c = z_turn.reshape(b, h_cab, t_len).contiguous()
        tc_c = theta_C.reshape(h_cab).contiguous()
        tk_c = theta_kappa.reshape(h_cab).contiguous()
        tv_c = theta_vip.reshape(h_cab).contiguous()
        evip_c = eta_vip.reshape(h_cab).contiguous()
        bbar_c = b_bar.reshape(h_cab).contiguous()
        bo_c = b_open.reshape(h_cab).contiguous()

        has_a_raw_override = 1 if a_raw_override is not None else 0
        if a_raw_override is not None:
            araw_c = a_raw_override.reshape(b, h_cab, t_len).contiguous()
        else:
            araw_c = torch.empty(0, device=dev, dtype=torch.float32)

        k_t_c = k_t.contiguous()
        q_t_c = q_t.contiguous()
        v_t_c = v_t.contiguous()

        z_per_step = 1 if z_slot.dim() == 4 else 0
        z_c = z_slot.contiguous()
        z_read_per_step = 1 if z_read.dim() == 4 else 0
        z_read_c = z_read.contiguous()
        trho_c = theta_rho.reshape(h_cab).contiguous()
        kap_c = kappa_ptr.reshape(h_cab).contiguous()
        gamma_per_step = 0 if gamma_t.dim() == 1 else 1
        gamt_c = gamma_t.reshape(h_cab).contiguous() if gamma_per_step == 0 else gamma_t.reshape(b, h_cab, t_len).contiguous()
        u_per_step = 1 if u_slot.dim() == 4 else 0
        u_c = u_slot.contiguous()
        wkv2lie_c = W_kv2lie.contiguous()

        k0_per_batch = 1 if K_mem_0.dim() == 4 else 0
        km0_c = K_mem_0.contiguous()
        v0_per_batch = 1 if V_mem_0.dim() == 4 else 0
        vm0_c = V_mem_0.contiguous()
        has_k_anchor = 1 if K_anchor is not None else 0
        if K_anchor is not None:
            ka_per_batch = 1 if K_anchor.dim() == 4 else 0
            ka_c = K_anchor.contiguous()
        else:
            ka_per_batch = 0
            ka_c = torch.empty(0, device=dev, dtype=torch.float32)

        has_phi0 = 1 if phi_0 is not None else 0
        if phi_0 is not None:
            phi0_per_batch = 1 if phi_0.dim() == 2 else 0
            phi0_c = phi_0.reshape(b, h_cab).contiguous() if phi0_per_batch else phi_0.reshape(h_cab).contiguous()
        else:
            phi0_per_batch = 0
            phi0_c = torch.empty(0, device=dev, dtype=torch.float32)

        has_occ0 = 1 if occ_0 is not None else 0
        if occ_0 is not None:
            occ0_per_batch = 1 if occ_0.dim() == 3 else 0
            occ0_c = occ_0.reshape(b, h_cab, K_CAB).contiguous() if occ0_per_batch else occ_0.reshape(h_cab, K_CAB).contiguous()
        else:
            occ0_per_batch = 0
            occ0_c = torch.empty(0, device=dev, dtype=torch.float32)

        val_u8 = valid_blk.to(dtype=torch.uint8).contiguous()
        torus_c = torus_theta.contiguous()
        z_roots, w_roots = _get_schur_buffers_cached(g_roots)
        wq_c = w_xattn_q.contiguous()
        wk_c = w_xattn_k.contiguous()
        wv_c = w_xattn_v.contiguous()
        gam_c = gamma_attn.reshape(h_cab).contiguous()
        tq_c = theta_q.contiguous()
        anc_c = anchor_bank.contiguous()
        pkm_c = P_km.contiguous()
        phimat_c = phi_mat.contiguous()
        psimat_c = psi_mat.contiguous()

        has_init = el_0 is not None
        if has_init:
            assert mu_0 is not None and lam_0 is not None
            el0_c = el_0.contiguous()
            mu0_c = mu_0.contiguous()
            lam0_c = lam_0.contiguous()
            vp0_c = v_prev_0.contiguous() if v_prev_0 is not None else torch.zeros(b, h_cab, D_STATE, device=dev, dtype=torch.float32)
            jp0_c = jac_prev_0.contiguous() if jac_prev_0 is not None else torch.zeros(b, h_cab, D_STATE, K_STAGES, device=dev, dtype=torch.float32)
            st0_u8 = (
                started_0.to(dtype=torch.uint8).contiguous()
                if started_0 is not None
                else torch.zeros(b, h_cab, device=dev, dtype=torch.uint8)
            )
        else:
            empty = torch.empty(0, device=dev, dtype=torch.float32)
            el0_c = mu0_c = lam0_c = vp0_c = jp0_c = empty
            st0_u8 = torch.empty(0, device=dev, dtype=torch.uint8)

        v_hat_seq = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        mu_read_seq = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        lam_diag_read_seq = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        v_kv_seq = torch.empty(b, h_cab, t_len, D_VAL, device=dev, dtype=torch.float32)
        phi_T = torch.empty(b, h_cab, device=dev, dtype=torch.float32)
        occ_T = torch.empty(b, h_cab, K_CAB, device=dev, dtype=torch.float32)
        K_mem_T = torch.empty(b, h_cab, K_CAB, D_KEY, device=dev, dtype=torch.float32)
        V_mem_T = torch.empty(b, h_cab, K_CAB, D_VAL, device=dev, dtype=torch.float32)
        el_T = torch.empty(b, h_cab, K_CAB, K_STAGES, device=dev, dtype=torch.float32)
        mu_T = torch.empty(b, h_cab, K_STAGES, device=dev, dtype=torch.float32)
        lam_T = torch.empty(b, h_cab, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
        v_prev_T = torch.empty(b, h_cab, D_STATE, device=dev, dtype=torch.float32)
        jac_prev_T = torch.empty(b, h_cab, D_STATE, K_STAGES, device=dev, dtype=torch.float32)
        started_T_u8 = torch.empty(b, h_cab, device=dev, dtype=torch.uint8)
        a_t_seq = torch.empty(b, h_cab, t_len, device=dev, dtype=torch.float32)
        r_write_seq = torch.empty(b, h_cab, t_len, K_CAB, device=dev, dtype=torch.float32)
        p_read_seq = torch.empty(b, h_cab, t_len, K_CAB, device=dev, dtype=torch.float32)
        backpressure_seq = torch.empty(b, h_cab, t_len, device=dev, dtype=torch.float32)
        r_bar_seq = torch.empty(b, h_cab, t_len, device=dev, dtype=torch.float32)

        save_ckpt = 1 if (allow_ckpt and any(ctx.needs_input_grad)) else 0
        if save_ckpt:
            ckpt_buf = torch.empty((bh, num_chunks, 796), device=dev, dtype=torch.float32)
        else:
            ckpt_buf = torch.empty(1, device=dev, dtype=torch.float32)

        ext, fns = _get_kernels(dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        i_args = [
            b, h_cab, t_len, ckpt_stride, num_chunks, r_ops,
            int(has_init), int(save_ckpt),
            has_phi0, phi0_per_batch,
            has_occ0, occ0_per_batch,
            has_a_raw_override,
            k0_per_batch, v0_per_batch,
            has_k_anchor, ka_per_batch,
            z_per_step, z_read_per_step, gamma_per_step, u_per_step,
        ]
        f_args = [float(gamma_prior), float(lambda_eq), float(damping), float(temp_r), float(rho_persist)]
        p_args = [
            v_seq_c.data_ptr(),
            v0_seq_c.data_ptr(),
            el_c.data_ptr(),
            aw_c.data_ptr(),
            ccb_c.data_ptr(),
            pim_c.data_ptr(),
            alpha_c.data_ptr(),
            phimix_c.data_ptr(),
            psimix_c.data_ptr(),
            route_c.data_ptr(),
            zp_c.data_ptr(),
            zv_c.data_ptr(),
            zt_c.data_ptr(),
            tc_c.data_ptr(),
            tk_c.data_ptr(),
            tv_c.data_ptr(),
            evip_c.data_ptr(),
            bbar_c.data_ptr(),
            bo_c.data_ptr(),
            araw_c.data_ptr(),
            k_t_c.data_ptr(),
            q_t_c.data_ptr(),
            v_t_c.data_ptr(),
            z_c.data_ptr(),
            z_read_c.data_ptr(),
            trho_c.data_ptr(),
            kap_c.data_ptr(),
            gamt_c.data_ptr(),
            u_c.data_ptr(),
            wkv2lie_c.data_ptr(),
            km0_c.data_ptr(),
            vm0_c.data_ptr(),
            ka_c.data_ptr(),
            phi0_c.data_ptr(),
            occ0_c.data_ptr(),
            val_u8.data_ptr(),
            torus_c.data_ptr(),
            z_roots.data_ptr(),
            w_roots.data_ptr(),
            wq_c.data_ptr(),
            wk_c.data_ptr(),
            wv_c.data_ptr(),
            gam_c.data_ptr(),
            tq_c.data_ptr(),
            anc_c.data_ptr(),
            pkm_c.data_ptr(),
            phimat_c.data_ptr(),
            psimat_c.data_ptr(),
            el0_c.data_ptr(),
            mu0_c.data_ptr(),
            lam0_c.data_ptr(),
            vp0_c.data_ptr(),
            jp0_c.data_ptr(),
            st0_u8.data_ptr(),
            v_hat_seq.data_ptr(),
            mu_read_seq.data_ptr(),
            lam_diag_read_seq.data_ptr(),
            v_kv_seq.data_ptr(),
            phi_T.data_ptr(),
            occ_T.data_ptr(),
            K_mem_T.data_ptr(),
            V_mem_T.data_ptr(),
            el_T.data_ptr(),
            mu_T.data_ptr(),
            lam_T.data_ptr(),
            v_prev_T.data_ptr(),
            jac_prev_T.data_ptr(),
            started_T_u8.data_ptr(),
            a_t_seq.data_ptr(),
            r_write_seq.data_ptr(),
            p_read_seq.data_ptr(),
            backpressure_seq.data_ptr(),
            r_bar_seq.data_ptr(),
            ckpt_buf.data_ptr(),
        ]
        with torch.cuda.device(dev):
            ext.launch_kernel_raw(fns["cabinet_v137_1_fwd_kernel"], stream_ptr, bh, 256, 0, i_args, f_args, p_args)

        started_T = started_T_u8.to(dtype=torch.bool)
        ctx.mark_non_differentiable(started_T)
        ctx.mark_non_differentiable(a_t_seq)
        ctx.mark_non_differentiable(r_write_seq)
        ctx.mark_non_differentiable(p_read_seq)
        ctx.mark_non_differentiable(backpressure_seq)
        ctx.mark_non_differentiable(r_bar_seq)

        ctx.save_for_backward(
            v_seq_c,
            v0_seq_c,
            el_c,
            aw_c,
            ccb_c,
            pim_c,
            alpha_c,
            phimix_c,
            psimix_c,
            route_c,
            zp_c,
            zv_c,
            zt_c,
            tc_c,
            tk_c,
            tv_c,
            evip_c,
            bbar_c,
            bo_c,
            araw_c,
            k_t_c,
            q_t_c,
            v_t_c,
            z_c,
            z_read_c,
            trho_c,
            kap_c,
            gamt_c,
            u_c,
            wkv2lie_c,
            km0_c,
            ka_c,
            val_u8,
            torus_c,
            z_roots,
            w_roots,
            wq_c,
            wk_c,
            wv_c,
            gam_c,
            tq_c,
            anc_c,
            pkm_c,
            phimat_c,
            psimat_c,
            ckpt_buf,
        )
        ctx.cfg = {
            "b": b,
            "h_cab": h_cab,
            "t_len": t_len,
            "r_ops": r_ops,
            "ckpt_stride": ckpt_stride,
            "num_chunks": num_chunks,
            "zp_shape": tuple(z_patron.shape),
            "zv_shape": tuple(z_vip.shape),
            "zt_shape": tuple(z_turn.shape),
            "tc_shape": tuple(theta_C.shape),
            "tk_shape": tuple(theta_kappa.shape),
            "tv_shape": tuple(theta_vip.shape),
            "evip_shape": tuple(eta_vip.shape),
            "bbar_shape": tuple(b_bar.shape),
            "bo_shape": tuple(b_open.shape),
            "araw_shape": tuple(a_raw_override.shape) if a_raw_override is not None else (),
            "trho_shape": tuple(theta_rho.shape),
            "kap_shape": tuple(kappa_ptr.shape),
            "gamt_shape": tuple(gamma_t.shape),
            "gamma_shape": tuple(gamma_attn.shape),
            "phi0_shape": tuple(phi_0.shape) if phi_0 is not None else (),
            "occ0_shape": tuple(occ_0.shape) if occ_0 is not None else (),
            "has_init": has_init,
            "has_phi0": bool(has_phi0),
            "phi0_per_batch": phi0_per_batch,
            "has_occ0": bool(has_occ0),
            "occ0_per_batch": occ0_per_batch,
            "has_a_raw_override": bool(has_a_raw_override),
            "has_vp0": v_prev_0 is not None,
            "has_jp0": jac_prev_0 is not None,
            "k0_per_batch": k0_per_batch,
            "v0_per_batch": v0_per_batch,
            "has_k_anchor": bool(has_k_anchor),
            "ka_per_batch": ka_per_batch,
            "z_per_step": z_per_step,
            "z_read_per_step": z_read_per_step,
            "gamma_per_step": gamma_per_step,
            "u_per_step": u_per_step,
            "gamma_prior": float(gamma_prior),
            "lambda_eq": float(lambda_eq),
            "damping": float(damping),
            "temp_r": float(temp_r),
            "rho_persist": float(rho_persist),
            "needs_grad": tuple(ctx.needs_input_grad),
        }
        return (
            v_hat_seq,
            mu_read_seq,
            lam_diag_read_seq,
            v_kv_seq,
            phi_T,
            occ_T,
            K_mem_T,
            V_mem_T,
            el_T,
            mu_T,
            lam_T,
            v_prev_T,
            jac_prev_T,
            started_T,
            a_t_seq,
            r_write_seq,
            p_read_seq,
            backpressure_seq,
            r_bar_seq,
        )

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[Any, ...]:
        enforce_strict_fp32()
        (
            v_seq_c,
            v0_seq_c,
            el_c,
            aw_c,
            ccb_c,
            pim_c,
            alpha_c,
            phimix_c,
            psimix_c,
            route_c,
            zp_c,
            zv_c,
            zt_c,
            tc_c,
            tk_c,
            tv_c,
            evip_c,
            bbar_c,
            bo_c,
            araw_c,
            k_t_c,
            q_t_c,
            v_t_c,
            z_c,
            z_read_c,
            trho_c,
            kap_c,
            gamt_c,
            u_c,
            wkv2lie_c,
            km0_c,
            ka_c,
            val_u8,
            torus_c,
            z_roots,
            w_roots,
            wq_c,
            wk_c,
            wv_c,
            gam_c,
            tq_c,
            anc_c,
            pkm_c,
            phimat_c,
            psimat_c,
            ckpt_buf,
        ) = ctx.saved_tensors
        cfg = ctx.cfg
        b = cfg["b"]
        h_cab = cfg["h_cab"]
        t_len = cfg["t_len"]
        r_ops = cfg["r_ops"]
        bh = b * h_cab
        ckpt_stride = cfg["ckpt_stride"]
        num_chunks = cfg["num_chunks"]
        has_init = cfg["has_init"]
        has_phi0 = cfg["has_phi0"]
        has_occ0 = cfg["has_occ0"]
        has_a_raw_override = cfg["has_a_raw_override"]
        has_k_anchor = cfg["has_k_anchor"]
        dev = v_seq_c.device

        def _g(idx: int, shape: tuple[int, ...]) -> torch.Tensor:
            g = grad_outputs[idx]
            return g.contiguous() if g is not None else torch.zeros(shape, device=dev, dtype=torch.float32)

        d_v_hat_seq = _g(0, (b, h_cab, t_len, D_STATE))
        d_mu_read_seq = _g(1, (b, h_cab, t_len, K_STAGES))
        d_lam_diag_read_seq = _g(2, (b, h_cab, t_len, K_STAGES))
        d_v_kv_seq = _g(3, (b, h_cab, t_len, D_VAL))
        d_phi_T = _g(4, (b, h_cab))
        d_occ_T = _g(5, (b, h_cab, K_CAB))
        d_K_mem_T = _g(6, (b, h_cab, K_CAB, D_KEY))
        d_V_mem_T = _g(7, (b, h_cab, K_CAB, D_VAL))
        d_el_T = _g(8, (b, h_cab, K_CAB, K_STAGES))
        d_mu_T = _g(9, (b, h_cab, K_STAGES))
        d_lam_T = _g(10, (b, h_cab, K_STAGES, K_STAGES))
        d_v_prev_T = _g(11, (b, h_cab, D_STATE))
        d_jac_prev_T = _g(12, (b, h_cab, D_STATE, K_STAGES))

        d_v_seq = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        d_v0_seq = torch.empty(b, h_cab, t_len, D_STATE, device=dev, dtype=torch.float32)
        d_el = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        d_aw = torch.empty(b, h_cab, t_len, r_ops, device=dev, dtype=torch.float32)
        d_ccb = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        d_pim = torch.empty(b, h_cab, t_len, 4, device=dev, dtype=torch.float32)
        d_alpha = torch.empty(b, h_cab, t_len, K_STAGES, device=dev, dtype=torch.float32)
        d_phimix = torch.empty(b, h_cab, t_len, r_ops, device=dev, dtype=torch.float32)
        d_psimix = torch.empty(b, h_cab, t_len, r_ops, device=dev, dtype=torch.float32)
        d_route = torch.empty(b, h_cab, t_len, K_CAB, device=dev, dtype=torch.float32)
        d_zp = torch.empty(b, h_cab, t_len, device=dev, dtype=torch.float32)
        d_zv = torch.empty(b, h_cab, t_len, device=dev, dtype=torch.float32)
        d_zt = torch.empty(b, h_cab, t_len, device=dev, dtype=torch.float32)
        d_tc_b = torch.empty(b, h_cab, device=dev, dtype=torch.float32)
        d_tk_b = torch.empty(b, h_cab, device=dev, dtype=torch.float32)
        d_tv_b = torch.empty(b, h_cab, device=dev, dtype=torch.float32)
        d_evip_b = torch.empty(b, h_cab, device=dev, dtype=torch.float32)
        d_bbar_b = torch.empty(b, h_cab, device=dev, dtype=torch.float32)
        d_bo_b = torch.empty(b, h_cab, device=dev, dtype=torch.float32)
        empty = torch.empty(0, device=dev, dtype=torch.float32)
        d_araw = torch.empty(b, h_cab, t_len, device=dev, dtype=torch.float32) if has_a_raw_override else empty

        d_k_t = torch.empty(b, h_cab, t_len, D_KEY, device=dev, dtype=torch.float32)
        d_q_t = torch.empty(b, h_cab, t_len, D_KEY, device=dev, dtype=torch.float32)
        d_v_t = torch.empty(b, h_cab, t_len, D_VAL, device=dev, dtype=torch.float32)

        z_per_step = cfg["z_per_step"]
        z_read_per_step = cfg["z_read_per_step"]
        gamma_per_step = cfg["gamma_per_step"]
        u_per_step = cfg["u_per_step"]

        d_z_out = torch.empty(
            (b, h_cab, t_len, K_CAB) if z_per_step else (b, h_cab, K_CAB),
            device=dev, dtype=torch.float32,
        )
        d_z_read_out = torch.empty(
            (b, h_cab, t_len, K_CAB) if z_read_per_step else (b, h_cab, K_CAB),
            device=dev, dtype=torch.float32,
        )
        d_trho_b = torch.empty(b, h_cab, device=dev, dtype=torch.float32)
        d_kap_b = torch.empty(b, h_cab, device=dev, dtype=torch.float32)
        d_gamt_out = torch.empty(
            (b, h_cab, t_len) if gamma_per_step else (b, h_cab),
            device=dev, dtype=torch.float32,
        )
        d_u_out = torch.empty(
            (b, h_cab, t_len, D_KEY) if u_per_step else (b, h_cab, D_KEY),
            device=dev, dtype=torch.float32,
        )
        d_wkv2lie_b = torch.empty(b, h_cab, D_STATE, D_VAL, device=dev, dtype=torch.float64)

        d_km0_b = torch.empty(b, h_cab, K_CAB, D_KEY, device=dev, dtype=torch.float32)
        d_vm0_b = torch.empty(b, h_cab, K_CAB, D_VAL, device=dev, dtype=torch.float32)
        d_ka_b = torch.empty(b, h_cab, K_CAB, D_KEY, device=dev, dtype=torch.float32) if has_k_anchor else empty
        d_phi0_b = torch.empty(b, h_cab, device=dev, dtype=torch.float32) if has_phi0 else empty
        d_occ0_b = torch.empty(b, h_cab, K_CAB, device=dev, dtype=torch.float32) if has_occ0 else empty

        d_torus_b = torch.empty(b, h_cab, 4, 16, device=dev, dtype=torch.float32)
        d_B_schur_b = torch.empty(b, h_cab, 4, D_STATE, D_STATE, device=dev, dtype=torch.float32)
        d_wq_b = torch.empty(b, h_cab, XATTN_D, D_STATE, device=dev, dtype=torch.float32)
        d_wk_b = torch.empty(b, h_cab, XATTN_D, K_STAGES, device=dev, dtype=torch.float32)
        d_wv_b = torch.empty(b, h_cab, D_STATE, K_STAGES, device=dev, dtype=torch.float32)
        d_gamma_b = torch.empty(b, h_cab, device=dev, dtype=torch.float32)
        d_tq_b = torch.empty(b, h_cab, K_STAGES, device=dev, dtype=torch.float32)
        d_anchor_bank_bh = torch.empty(bh, r_ops, K_STAGES, D_STATE, device=dev, dtype=torch.float32)
        d_P_km_bh = torch.empty(bh, 4, K_STAGES, D_STATE, device=dev, dtype=torch.float32)
        d_phi_mat_bh = torch.empty(bh, r_ops, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
        d_psi_mat_bh = torch.empty(bh, r_ops, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)

        if has_init:
            d_el0 = torch.empty(b, h_cab, K_CAB, K_STAGES, device=dev, dtype=torch.float32)
            d_mu0 = torch.empty(b, h_cab, K_STAGES, device=dev, dtype=torch.float32)
            d_lam0 = torch.empty(b, h_cab, K_STAGES, K_STAGES, device=dev, dtype=torch.float32)
            d_vp0 = torch.empty(b, h_cab, D_STATE, device=dev, dtype=torch.float32)
            d_jp0 = torch.empty(b, h_cab, D_STATE, K_STAGES, device=dev, dtype=torch.float32)
        else:
            d_el0 = d_mu0 = d_lam0 = d_vp0 = d_jp0 = empty

        ext, fns = _get_kernels(dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        smem_bytes = cabinet_v137_1_bwd_smem_bytes(ckpt_stride)
        i_args = [
            b, h_cab, t_len, ckpt_stride, num_chunks, r_ops, int(has_init),
            int(has_phi0), int(has_occ0), int(has_a_raw_override),
            cfg["k0_per_batch"], cfg["v0_per_batch"],
            int(has_k_anchor), cfg["ka_per_batch"],
            z_per_step, z_read_per_step, gamma_per_step, u_per_step,
        ]
        f_args = [cfg["gamma_prior"], cfg["lambda_eq"], cfg["damping"], cfg["temp_r"], cfg["rho_persist"]]
        p_args = [
            v_seq_c.data_ptr(),
            v0_seq_c.data_ptr(),
            el_c.data_ptr(),
            aw_c.data_ptr(),
            ccb_c.data_ptr(),
            pim_c.data_ptr(),
            alpha_c.data_ptr(),
            phimix_c.data_ptr(),
            psimix_c.data_ptr(),
            route_c.data_ptr(),
            zp_c.data_ptr(),
            zv_c.data_ptr(),
            zt_c.data_ptr(),
            tc_c.data_ptr(),
            tk_c.data_ptr(),
            tv_c.data_ptr(),
            evip_c.data_ptr(),
            bbar_c.data_ptr(),
            bo_c.data_ptr(),
            araw_c.data_ptr(),
            k_t_c.data_ptr(),
            q_t_c.data_ptr(),
            v_t_c.data_ptr(),
            z_c.data_ptr(),
            z_read_c.data_ptr(),
            trho_c.data_ptr(),
            kap_c.data_ptr(),
            gamt_c.data_ptr(),
            u_c.data_ptr(),
            wkv2lie_c.data_ptr(),
            km0_c.data_ptr(),
            ka_c.data_ptr(),
            val_u8.data_ptr(),
            torus_c.data_ptr(),
            z_roots.data_ptr(),
            w_roots.data_ptr(),
            wq_c.data_ptr(),
            wk_c.data_ptr(),
            wv_c.data_ptr(),
            gam_c.data_ptr(),
            tq_c.data_ptr(),
            anc_c.data_ptr(),
            pkm_c.data_ptr(),
            phimat_c.data_ptr(),
            psimat_c.data_ptr(),
            ckpt_buf.data_ptr(),
            d_v_hat_seq.data_ptr(),
            d_mu_read_seq.data_ptr(),
            d_lam_diag_read_seq.data_ptr(),
            d_v_kv_seq.data_ptr(),
            d_phi_T.data_ptr(),
            d_occ_T.data_ptr(),
            d_K_mem_T.data_ptr(),
            d_V_mem_T.data_ptr(),
            d_el_T.data_ptr(),
            d_mu_T.data_ptr(),
            d_lam_T.data_ptr(),
            d_v_prev_T.data_ptr(),
            d_jac_prev_T.data_ptr(),
            d_v_seq.data_ptr(),
            d_v0_seq.data_ptr(),
            d_el.data_ptr(),
            d_aw.data_ptr(),
            d_ccb.data_ptr(),
            d_pim.data_ptr(),
            d_alpha.data_ptr(),
            d_phimix.data_ptr(),
            d_psimix.data_ptr(),
            d_route.data_ptr(),
            d_zp.data_ptr(),
            d_zv.data_ptr(),
            d_zt.data_ptr(),
            d_tc_b.data_ptr(),
            d_tk_b.data_ptr(),
            d_tv_b.data_ptr(),
            d_evip_b.data_ptr(),
            d_bbar_b.data_ptr(),
            d_bo_b.data_ptr(),
            d_araw.data_ptr(),
            d_k_t.data_ptr(),
            d_q_t.data_ptr(),
            d_v_t.data_ptr(),
            d_z_out.data_ptr(),
            d_z_read_out.data_ptr(),
            d_trho_b.data_ptr(),
            d_kap_b.data_ptr(),
            d_gamt_out.data_ptr(),
            d_u_out.data_ptr(),
            d_wkv2lie_b.data_ptr(),
            d_km0_b.data_ptr(),
            d_vm0_b.data_ptr(),
            d_ka_b.data_ptr(),
            d_phi0_b.data_ptr(),
            d_occ0_b.data_ptr(),
            d_torus_b.data_ptr(),
            d_B_schur_b.data_ptr(),
            d_wq_b.data_ptr(),
            d_wk_b.data_ptr(),
            d_wv_b.data_ptr(),
            d_gamma_b.data_ptr(),
            d_tq_b.data_ptr(),
            d_anchor_bank_bh.data_ptr(),
            d_P_km_bh.data_ptr(),
            d_phi_mat_bh.data_ptr(),
            d_psi_mat_bh.data_ptr(),
            d_el0.data_ptr(),
            d_mu0.data_ptr(),
            d_lam0.data_ptr(),
            d_vp0.data_ptr(),
            d_jp0.data_ptr(),
        ]
        with torch.cuda.device(dev):
            ext.launch_kernel_raw(fns["cabinet_v137_1_bwd_kernel"], stream_ptr, bh, 256, smem_bytes, i_args, f_args, p_args)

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
        d_anchor_bank = _det_sum(d_anchor_bank_bh.view(b, h_cab, r_ops, K_STAGES, D_STATE))
        d_P_km = _det_sum(d_P_km_bh.view(b, h_cab, 4, K_STAGES, D_STATE))
        d_phi_mat = _det_sum(d_phi_mat_bh.view(b, h_cab, r_ops, K_STAGES, K_STAGES))
        d_psi_mat = _det_sum(d_psi_mat_bh.view(b, h_cab, r_ops, K_STAGES, K_STAGES))

        d_tc_fin = _det_sum(d_tc_b).view(cfg["tc_shape"])
        d_tk_fin = _det_sum(d_tk_b).view(cfg["tk_shape"])
        d_tv_fin = _det_sum(d_tv_b).view(cfg["tv_shape"])
        d_evip_fin = _det_sum(d_evip_b).view(cfg["evip_shape"])
        d_bbar_fin = _det_sum(d_bbar_b).view(cfg["bbar_shape"])
        d_bo_fin = _det_sum(d_bo_b).view(cfg["bo_shape"])

        d_z_fin = d_z_out if z_per_step else _det_sum(d_z_out)
        d_z_read_fin = d_z_read_out if z_read_per_step else _det_sum(d_z_read_out)
        d_trho_fin = _det_sum(d_trho_b).view(cfg["trho_shape"])
        d_kap_fin = _det_sum(d_kap_b).view(cfg["kap_shape"])
        d_gamt_fin = d_gamt_out.view(cfg["gamt_shape"]) if gamma_per_step else _det_sum(d_gamt_out).view(cfg["gamt_shape"])
        d_u_fin = d_u_out if u_per_step else _det_sum(d_u_out)
        d_wkv2lie_fin = d_wkv2lie_b.sum(dim=0).to(dtype=torch.float32)
        d_km0_fin = d_km0_b if cfg["k0_per_batch"] else _det_sum(d_km0_b)
        d_vm0_fin = d_vm0_b if cfg["v0_per_batch"] else _det_sum(d_vm0_b)
        if has_k_anchor:
            d_ka_fin = d_ka_b if cfg["ka_per_batch"] else _det_sum(d_ka_b)
        else:
            d_ka_fin = None
        if has_phi0:
            d_phi0_fin = (d_phi0_b if cfg["phi0_per_batch"] else _det_sum(d_phi0_b)).view(cfg["phi0_shape"])
        else:
            d_phi0_fin = None
        if has_occ0:
            d_occ0_fin = (d_occ0_b if cfg["occ0_per_batch"] else _det_sum(d_occ0_b)).view(cfg["occ0_shape"])
        else:
            d_occ0_fin = None

        needs = cfg["needs_grad"]
        return (
            d_v_seq if needs[0] else None,
            d_v0_seq if needs[1] else None,
            d_el if needs[2] else None,
            d_aw if needs[3] else None,
            d_ccb if needs[4] else None,
            d_pim if needs[5] else None,
            d_alpha if needs[6] else None,
            d_phimix if needs[7] else None,
            d_psimix if needs[8] else None,
            d_route if needs[9] else None,
            d_zp.view(cfg["zp_shape"]) if needs[10] else None,
            d_zv.view(cfg["zv_shape"]) if needs[11] else None,
            d_zt.view(cfg["zt_shape"]) if needs[12] else None,
            d_tc_fin if needs[13] else None,
            d_tk_fin if needs[14] else None,
            d_tv_fin if needs[15] else None,
            d_evip_fin if needs[16] else None,
            d_bbar_fin if needs[17] else None,
            d_bo_fin if needs[18] else None,
            d_k_t if needs[19] else None,
            d_q_t if needs[20] else None,
            d_v_t if needs[21] else None,
            d_z_fin if needs[22] else None,
            d_z_read_fin if needs[23] else None,
            d_trho_fin if needs[24] else None,
            d_kap_fin if needs[25] else None,
            d_gamt_fin if needs[26] else None,
            d_u_fin if needs[27] else None,
            d_wkv2lie_fin if needs[28] else None,
            d_km0_fin if needs[29] else None,
            d_vm0_fin if needs[30] else None,
            d_phi0_fin if (has_phi0 and needs[31]) else None,
            d_occ0_fin if (has_occ0 and needs[32]) else None,
            d_araw.view(cfg["araw_shape"]) if (has_a_raw_override and needs[33]) else None,
            None,  # valid_blk
            d_torus if needs[35] else None,
            d_g_roots if needs[36] else None,
            d_wq if needs[37] else None,
            d_wk if needs[38] else None,
            d_wv if needs[39] else None,
            d_gamma if needs[40] else None,
            d_tq if needs[41] else None,
            d_anchor_bank if needs[42] else None,
            d_P_km if needs[43] else None,
            d_phi_mat if needs[44] else None,
            d_psi_mat if needs[45] else None,
            d_el0 if (has_init and needs[46]) else None,
            d_mu0 if (has_init and needs[47]) else None,
            d_lam0 if (has_init and needs[48]) else None,
            d_vp0 if (has_init and cfg["has_vp0"] and needs[49]) else None,
            d_jp0 if (has_init and cfg["has_jp0"] and needs[50]) else None,
            None,  # started_0
            d_ka_fin if (has_k_anchor and needs[52]) else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def persistent_cabinet_v137_1_autograd(
    v_seq: torch.Tensor,
    v0_seq: torch.Tensor,
    erase_logit: torch.Tensor,
    aw: torch.Tensor,
    c_cb: torch.Tensor,
    pi_m: torch.Tensor,
    alpha: torch.Tensor,
    phi_mix: torch.Tensor,
    psi_mix: torch.Tensor,
    route_lie: torch.Tensor,
    z_patron: torch.Tensor,
    z_vip: torch.Tensor,
    z_turn: torch.Tensor,
    theta_C: torch.Tensor,
    theta_kappa: torch.Tensor,
    theta_vip: torch.Tensor,
    eta_vip: torch.Tensor,
    b_bar: torch.Tensor,
    b_open: torch.Tensor,
    k_t: torch.Tensor,
    q_t: torch.Tensor,
    v_t: torch.Tensor,
    z_slot: torch.Tensor,
    z_read: torch.Tensor,
    theta_rho: torch.Tensor,
    kappa_ptr: torch.Tensor,
    gamma_t: torch.Tensor,
    u_slot: torch.Tensor,
    W_kv2lie: torch.Tensor,
    K_mem_0: torch.Tensor,
    V_mem_0: torch.Tensor,
    valid_blk: torch.Tensor,
    torus_theta: torch.Tensor,
    g_roots: torch.Tensor,
    w_xattn_q: torch.Tensor,
    w_xattn_k: torch.Tensor,
    w_xattn_v: torch.Tensor,
    gamma_attn: torch.Tensor,
    theta_q: torch.Tensor,
    anchor_bank: torch.Tensor,
    P_km: torch.Tensor,
    phi_mat: torch.Tensor,
    psi_mat: torch.Tensor,
    phi_0: torch.Tensor | None = None,
    occ_0: torch.Tensor | None = None,
    a_raw_override: torch.Tensor | None = None,
    init_state: tuple[torch.Tensor, ...] | None = None,
    gamma_prior: float = 0.3,
    lambda_eq: float = 0.30,
    damping: float = 0.02,
    temp_r: float = 1.0,
    ckpt_stride: int = 16,
    K_anchor: torch.Tensor | None = None,
    rho_persist: float = 1.0,
) -> tuple[torch.Tensor, ...]:
    """Clean Python wrapper for PersistentCabinetV137_1Autograd (supports 3D H=1 or 4D H>=1 and [..., 36] packed lam0)."""
    assert 0.0 < float(rho_persist) <= 1.0, f"rho_persist must be in (0, 1], got {rho_persist}"
    if init_state is not None:
        if len(init_state) == 8:
            if phi_0 is None:
                phi_0 = init_state[0]
            if occ_0 is None:
                occ_0 = init_state[1]
            init_state = init_state[2:]
        elif len(init_state) == 5:
            if phi_0 is None:
                phi_0 = init_state[0]
            if occ_0 is None:
                occ_0 = init_state[1]
            init_state = init_state[2:]

    unheaded = v_seq.dim() == 3
    if unheaded:
        b, t_len, _ = v_seq.shape
        v_seq = v_seq.unsqueeze(1)
        v0_seq = v0_seq.unsqueeze(1)
        erase_logit = erase_logit.unsqueeze(1)
        aw = aw.unsqueeze(1)
        c_cb = c_cb.unsqueeze(1)
        pi_m = pi_m.unsqueeze(1)
        alpha = alpha.unsqueeze(1)
        phi_mix = phi_mix.unsqueeze(1)
        psi_mix = psi_mix.unsqueeze(1)
        route_lie = route_lie.unsqueeze(1)
        z_patron = z_patron.reshape(b, 1, t_len)
        z_vip = z_vip.reshape(b, 1, t_len)
        z_turn = z_turn.reshape(b, 1, t_len)
        theta_C = theta_C.reshape(1)
        theta_kappa = theta_kappa.reshape(1)
        theta_vip = theta_vip.reshape(1)
        eta_vip = eta_vip.reshape(1)
        b_bar = b_bar.reshape(1)
        b_open = b_open.reshape(1)
        if a_raw_override is not None:
            a_raw_override = a_raw_override.reshape(b, 1, t_len)
        k_t = k_t.unsqueeze(1)
        q_t = q_t.unsqueeze(1)
        v_t = v_t.unsqueeze(1)
        z_slot = z_slot.unsqueeze(0) if z_slot.dim() == 1 else z_slot.unsqueeze(1)
        z_read = z_read.unsqueeze(0) if z_read.dim() == 1 else z_read.unsqueeze(1)
        theta_rho = theta_rho.reshape(1)
        kappa_ptr = kappa_ptr.reshape(1)
        gamma_t = (
            gamma_t.reshape(1)
            if (gamma_t.dim() == 0 or (gamma_t.dim() == 1 and gamma_t.shape[0] == 1))
            else gamma_t.reshape(b, 1, t_len)
        )
        u_slot = u_slot.unsqueeze(0) if u_slot.dim() == 1 else u_slot.unsqueeze(1)
        W_kv2lie = W_kv2lie.unsqueeze(0)
        K_mem_0 = K_mem_0.unsqueeze(0) if K_mem_0.dim() == 2 else K_mem_0.unsqueeze(1)
        V_mem_0 = V_mem_0.unsqueeze(0) if V_mem_0.dim() == 2 else V_mem_0.unsqueeze(1)
        if K_anchor is not None:
            K_anchor = K_anchor.unsqueeze(0) if K_anchor.dim() == 2 else K_anchor.unsqueeze(1)
        if phi_0 is not None:
            phi_0 = phi_0.reshape(1) if phi_0.dim() == 0 else phi_0.reshape(b, 1)
        if occ_0 is not None:
            occ_0 = occ_0.unsqueeze(0) if occ_0.dim() == 1 else occ_0.unsqueeze(1)
        torus_theta = torus_theta.unsqueeze(0)
        g_roots = g_roots.unsqueeze(0)
        w_xattn_q = w_xattn_q.unsqueeze(0)
        w_xattn_k = w_xattn_k.unsqueeze(0)
        w_xattn_v = w_xattn_v.unsqueeze(0)
        gamma_attn = gamma_attn.reshape(1)
        theta_q = theta_q.unsqueeze(0)
        anchor_bank = anchor_bank.unsqueeze(0)
        P_km = P_km.unsqueeze(0)
        phi_mat = phi_mat.unsqueeze(0)
        psi_mat = psi_mat.unsqueeze(0)
        if init_state is not None:
            init_state = tuple(x.unsqueeze(1) for x in init_state)

    if init_state is not None:
        if len(init_state) == 3:
            el0, mu0, lam0 = init_state
            vp0 = jp0 = st0 = None
        else:
            el0, mu0, lam0, vp0, jp0, st0 = init_state
        if lam0.dim() >= 1 and lam0.shape[-1] == _SPD8_UTRI_DIM:
            lam0 = unpack_spd8_upper(lam0)
    else:
        el0 = mu0 = lam0 = vp0 = jp0 = st0 = None

    outs = PersistentCabinetV137_1Autograd.apply(
        v_seq,
        v0_seq,
        erase_logit,
        aw,
        c_cb,
        pi_m,
        alpha,
        phi_mix,
        psi_mix,
        route_lie,
        z_patron,
        z_vip,
        z_turn,
        theta_C,
        theta_kappa,
        theta_vip,
        eta_vip,
        b_bar,
        b_open,
        k_t,
        q_t,
        v_t,
        z_slot,
        z_read,
        theta_rho,
        kappa_ptr,
        gamma_t,
        u_slot,
        W_kv2lie,
        K_mem_0,
        V_mem_0,
        phi_0,
        occ_0,
        a_raw_override,
        valid_blk,
        torus_theta,
        g_roots,
        w_xattn_q,
        w_xattn_k,
        w_xattn_v,
        gamma_attn,
        theta_q,
        anchor_bank,
        P_km,
        phi_mat,
        psi_mat,
        el0,
        mu0,
        lam0,
        vp0,
        jp0,
        st0,
        K_anchor,
        float(gamma_prior),
        float(lambda_eq),
        float(damping),
        float(temp_r),
        float(rho_persist),
        int(ckpt_stride),
        bool(torch.is_grad_enabled()),
    )
    if unheaded:
        return tuple(x.squeeze(1) for x in outs)
    return outs


# ==============================================================================
# Verification & AST Zero-Scaffold Self-Checks
# ==============================================================================


def check_ast_zero_scaffold_v137_1() -> dict[str, Any]:
    """Scan this module's Python AST and CUDA source for zero-scaffold compliance."""
    src_path = pathlib.Path(__file__).resolve()
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=src_path.name)

    forbidden_idents = {
        "tol", "logdet", "slogdet", "tr_exc", "occ_mask", "self_mask",
        "is_self", "s_maha", "alpha_q", "surprise", "re", "regex",
    }
    forbidden_attrs = {
        "clamp", "clamp_", "clamp_min", "clamp_min_", "clamp_max", "clamp_max_",
        "logdet", "slogdet", "masked_fill", "masked_fill_", "detach", "detach_",
        "round", "floor", "ceil", "trunc",
    }
    forbidden_calls = {"min", "max", "round", "floor", "ceil", "trunc"}
    task_branch_tokens = ("core", "babilong", "statebench", "is_core", "is_bb")

    violations: list[str] = []
    block_dims: dict[str, list[int]] = {}
    for node in ast.walk(tree):
        ln = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name in ("re", "regex") or a.name.startswith(("re.", "regex.")):
                    violations.append(f"line {ln}: forbidden import {a.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module in ("re", "regex") or (node.module or "").startswith(("re.", "regex.")):
                violations.append(f"line {ln}: forbidden from {node.module} import")
        elif isinstance(node, ast.Attribute):
            if node.attr in forbidden_attrs:
                violations.append(f"line {ln}: forbidden .{node.attr}")
            if "mask" in node.attr.lower():
                violations.append(f"line {ln}: forbidden mask attr .{node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in forbidden_idents:
                violations.append(f"line {ln}: forbidden ident {node.id}")
            if "mask" in node.id.lower():
                violations.append(f"line {ln}: forbidden mask ident {node.id}")
            if node.id in forbidden_calls:
                violations.append(f"line {ln}: forbidden builtin {node.id}")
        elif isinstance(node, ast.arg) and "mask" in node.arg.lower():
            violations.append(f"line {ln}: forbidden mask arg {node.arg}")
        elif isinstance(node, ast.If):
            test_src = ast.unparse(node.test).lower()
            if any(tok in test_src for tok in task_branch_tokens):
                violations.append(f"line {ln}: forbidden task branch {test_src}")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "launch_kernel_raw"
            and len(node.args) >= 4
        ):
            fn_arg = ast.unparse(node.args[0])
            blk_arg = node.args[3]
            if isinstance(blk_arg, ast.Constant) and isinstance(blk_arg.value, int):
                block_dims.setdefault(fn_arg, []).append(int(blk_arg.value))
            else:
                violations.append(f"line {ln}: non-constant blockDim for {fn_arg}")

    cuda_banned = (
        "fmaxf", "fminf", "fmax(", "fmin(", "atomicAdd",
        "__expf", "__cosf", "__sinf", "__tanf", "__powf", "__fdividef", "__frsqrt_rn",
        "micro_ring", "Op2",
    )
    for tok in cuda_banned:
        if tok in _CUDA_V137_1_SRC:
            violations.append(f"cuda: forbidden token {tok}")

    fwd_blks = block_dims.get("fns['cabinet_v137_1_fwd_kernel']", [])
    bwd_blks = block_dims.get("fns['cabinet_v137_1_bwd_kernel']", [])
    if fwd_blks != [256] or bwd_blks != [256]:
        violations.append(f"blockDim mismatch: {block_dims}")
    if PUBLIC_BEAT_CLAIM is not False or IS_GENERAL_MODEL is not False:
        violations.append("governance flags must be False")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "violation_count": len(violations),
        "atomicadd_count": int(_CUDA_V137_1_SRC.count("atomicAdd")),
        "block_dims": block_dims,
    }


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
            cos = float(F.cosine_similarity(r.unsqueeze(0), g.unsqueeze(0), dim=-1, eps=1e-30).item())
    return abs_val, rel_norm, cos, rn


def _make_v137_1_inputs(
    b: int,
    h_cab: int | None,
    t_len: int,
    dev: torch.device,
    gen: torch.Generator,
    use_init: bool = False,
    use_phi0: bool = False,
    use_occ0: bool = False,
    a_raw_const: float | None = None,
    use_a_raw_override: bool = False,
    started_val: bool | None = None,
    seq_kv_params: bool = False,
    broadcast_kv0: bool = False,
    route_first_slot: bool = False,
    zero_kv2lie: bool = False,
    all_valid: bool = False,
    use_k_anchor: bool = False,
    r_ops: int = 8,
) -> dict[str, Any]:
    assert r_ops in (8, 10), f"r_ops must be 8 or 10; got {r_ops}"
    unheaded = h_cab is None
    h = 1 if unheaded else h_cab
    shape_bt = (b, t_len) if unheaded else (b, h, t_len)
    shape_h = () if unheaded else (h,)

    def _r(*sz: int, scale: float = 1.0) -> torch.Tensor:
        return (scale * torch.randn(*sz, generator=gen)).to(dev).requires_grad_(True)

    v_seq = _r(*shape_bt, 32, scale=0.3)
    v0_seq = _r(*shape_bt, 32, scale=0.3)
    el = (-1.0 + 0.5 * torch.randn(*shape_bt, 8, generator=gen)).to(dev).requires_grad_(True)
    aw = torch.softmax(torch.randn(*shape_bt, r_ops, generator=gen), dim=-1).to(dev).requires_grad_(True)
    ccb = (-0.5 + 0.2 * torch.randn(*shape_bt, 8, generator=gen)).to(dev).requires_grad_(True)
    pi_m = torch.softmax(torch.randn(*shape_bt, 4, generator=gen), dim=-1).to(dev).requires_grad_(True)
    alpha = torch.sigmoid(torch.randn(*shape_bt, 8, generator=gen)).to(dev).requires_grad_(True)
    phi_mix = torch.softmax(torch.randn(*shape_bt, r_ops, generator=gen), dim=-1).to(dev).requires_grad_(True)
    psi_mix = torch.softmax(torch.randn(*shape_bt, r_ops, generator=gen), dim=-1).to(dev).requires_grad_(True)

    anchor_bank = _r(*shape_h, r_ops, 8, 32, scale=0.45)
    P_km = _r(*shape_h, 4, 8, 32, scale=0.32)
    phi_mat = _r(*shape_h, r_ops, 8, 8, scale=0.15)
    psi_mat = _r(*shape_h, r_ops, 8, 8, scale=0.15)

    if route_first_slot:
        rt_t = torch.zeros(*shape_bt, 8, dtype=torch.float32)
        rt_t[..., 0] = 1.0
        route_lie = rt_t.to(dev).requires_grad_(True)
    else:
        route_lie = torch.softmax(torch.randn(*shape_bt, 8, generator=gen), dim=-1).to(dev).requires_grad_(True)

    z_patron = _r(*shape_bt, scale=0.6)
    z_vip = _r(*shape_bt, scale=0.6)
    z_turn = _r(*shape_bt, scale=0.6)

    if unheaded:
        theta_C = (0.5 * torch.randn(1, generator=gen)).squeeze(0).to(dev).requires_grad_(True)
        theta_kappa = (0.3 + 0.4 * torch.randn(1, generator=gen)).squeeze(0).to(dev).requires_grad_(True)
        theta_vip = (0.2 + 0.4 * torch.randn(1, generator=gen)).squeeze(0).to(dev).requires_grad_(True)
        b_open = (0.4 * torch.randn(1, generator=gen)).squeeze(0).to(dev).requires_grad_(True)
    else:
        theta_C = (0.5 * torch.randn(h, generator=gen)).to(dev).requires_grad_(True)
        theta_kappa = (0.3 + 0.4 * torch.randn(h, generator=gen)).to(dev).requires_grad_(True)
        theta_vip = (0.2 + 0.4 * torch.randn(h, generator=gen)).to(dev).requires_grad_(True)
        b_open = (0.4 * torch.randn(h, generator=gen)).to(dev).requires_grad_(True)

    if a_raw_const is not None:
        a_raw_override = torch.full(shape_bt, float(a_raw_const), device=dev, dtype=torch.float32).requires_grad_(True)
    elif use_a_raw_override:
        a_raw_override = torch.sigmoid(torch.randn(*shape_bt, generator=gen)).to(dev).requires_grad_(True)
    else:
        a_raw_override = None

    k_t = _r(*shape_bt, D_KEY, scale=0.4)
    q_t = _r(*shape_bt, D_KEY, scale=0.4)
    v_t = _r(*shape_bt, D_VAL, scale=0.3)

    if seq_kv_params:
        z_slot = _r(*shape_bt, K_CAB, scale=0.3)
        z_read = _r(*shape_bt, K_CAB, scale=0.3)
        gamma_t = torch.sigmoid(torch.randn(*shape_bt, generator=gen)).to(dev).requires_grad_(True)
        u_slot = _r(*shape_bt, D_KEY, scale=0.3)
    else:
        z_slot = _r(*shape_h, K_CAB, scale=0.3)
        z_read = _r(*shape_h, K_CAB, scale=0.3)
        if unheaded:
            gamma_t = torch.sigmoid(torch.randn(1, generator=gen)).squeeze(0).to(dev).requires_grad_(True)
        else:
            gamma_t = torch.sigmoid(torch.randn(h, generator=gen)).to(dev).requires_grad_(True)
        u_slot = _r(*shape_h, D_KEY, scale=0.3)

    if unheaded:
        theta_rho = (0.4 * torch.randn(1, generator=gen)).squeeze(0).to(dev).requires_grad_(True)
        kappa_ptr = (1.5 + 0.5 * torch.randn(1, generator=gen)).squeeze(0).to(dev).requires_grad_(True)
    else:
        theta_rho = (0.4 * torch.randn(h, generator=gen)).to(dev).requires_grad_(True)
        kappa_ptr = (1.5 + 0.5 * torch.randn(h, generator=gen)).to(dev).requires_grad_(True)

    if zero_kv2lie:
        W_kv2lie = torch.zeros(*shape_h, D_STATE, D_VAL, device=dev, dtype=torch.float32).requires_grad_(True)
    else:
        W_kv2lie = _r(*shape_h, D_STATE, D_VAL, scale=0.15)

    sh_kv0 = shape_h if broadcast_kv0 else ((b,) if unheaded else (b, h))
    km0_raw = torch.randn(*sh_kv0, K_CAB, D_KEY, generator=gen)
    km0_raw = km0_raw * torch.rsqrt((km0_raw * km0_raw).sum(dim=-1, keepdim=True) + 1e-6)
    K_mem_0 = km0_raw.to(dev).requires_grad_(True)
    V_mem_0 = _r(*sh_kv0, K_CAB, D_VAL, scale=0.2)
    if use_k_anchor:
        g_ka = torch.Generator(device="cpu").manual_seed(int(gen.initial_seed()) + 77777)
        ka_raw = torch.randn(*sh_kv0, K_CAB, D_KEY, generator=g_ka)
        ka_raw = ka_raw * torch.rsqrt((ka_raw * ka_raw).sum(dim=-1, keepdim=True) + 1e-6)
        K_anchor = ka_raw.to(dev).requires_grad_(True)
    else:
        K_anchor = None

    if use_phi0:
        if broadcast_kv0:
            phi_0 = (
                (0.5 * torch.randn(1, generator=gen)).squeeze(0).to(dev).requires_grad_(True)
                if unheaded
                else (0.5 * torch.randn(h, generator=gen)).to(dev).requires_grad_(True)
            )
        else:
            sh_p0 = (b,) if unheaded else (b, h)
            phi_0 = _r(*sh_p0, scale=0.5)
    else:
        phi_0 = None

    if use_occ0:
        occ_0 = (0.05 + 0.80 * torch.rand(*sh_kv0, K_CAB, generator=gen)).to(dev).requires_grad_(True)
    else:
        occ_0 = None

    if all_valid:
        valid_blk = torch.ones(b, t_len, dtype=torch.bool, device=dev)
    else:
        valid_blk = (torch.rand(b, t_len, generator=gen) > 0.15).to(dev)
        if t_len > 2:
            valid_blk[:, 0] = False
            valid_blk[:, -1] = False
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

    init_state = None
    if use_init:
        sh_b = (b,) if unheaded else (b, h)
        if route_first_slot:
            mu0 = _r(*sh_b, 8, scale=0.2)
            with torch.no_grad():
                el0_t = torch.zeros(*sh_b, 8, 8, device=dev)
                el0_t[..., 0, :] = mu0
            el0 = el0_t.requires_grad_(True)
        else:
            el0 = _r(*sh_b, 8, 8, scale=0.2)
            mu0 = _r(*sh_b, 8, scale=0.2)
        lm = 0.2 * torch.randn(*sh_b, 8, 8, generator=gen)
        lam0 = (lm @ lm.transpose(-1, -2) + 0.35 * torch.eye(8)).to(dev).requires_grad_(True)
        vp0 = _r(*sh_b, 32, scale=0.2)
        jp0 = _r(*sh_b, 32, 8, scale=0.15)
        if started_val is None:
            st0 = (torch.rand(*sh_b, generator=gen) > 0.4).to(dev)
        else:
            st0 = torch.full(sh_b, bool(started_val), dtype=torch.bool, device=dev)
        init_state = (el0, mu0, lam0, vp0, jp0, st0)

    if unheaded:
        eta_vip = (0.3 + 0.4 * torch.randn(1, generator=gen)).squeeze(0).to(dev).requires_grad_(True)
        b_bar = (0.2 + 0.5 * torch.randn(1, generator=gen)).squeeze(0).to(dev).requires_grad_(True)
    else:
        eta_vip = (0.3 + 0.4 * torch.randn(h, generator=gen)).to(dev).requires_grad_(True)
        b_bar = (0.2 + 0.5 * torch.randn(h, generator=gen)).to(dev).requires_grad_(True)

    return dict(
        v_seq=v_seq,
        v0_seq=v0_seq,
        erase_logit=el,
        aw=aw,
        c_cb=ccb,
        pi_m=pi_m,
        alpha=alpha,
        phi_mix=phi_mix,
        psi_mix=psi_mix,
        route_lie=route_lie,
        z_patron=z_patron,
        z_vip=z_vip,
        z_turn=z_turn,
        theta_C=theta_C,
        theta_kappa=theta_kappa,
        theta_vip=theta_vip,
        eta_vip=eta_vip,
        b_bar=b_bar,
        b_open=b_open,
        k_t=k_t,
        q_t=q_t,
        v_t=v_t,
        z_slot=z_slot,
        z_read=z_read,
        theta_rho=theta_rho,
        kappa_ptr=kappa_ptr,
        gamma_t=gamma_t,
        u_slot=u_slot,
        W_kv2lie=W_kv2lie,
        K_mem_0=K_mem_0,
        V_mem_0=V_mem_0,
        K_anchor=K_anchor,
        phi_0=phi_0,
        occ_0=occ_0,
        a_raw_override=a_raw_override,
        valid_blk=valid_blk,
        torus_theta=torus,
        g_roots=g_roots,
        w_xattn_q=wq,
        w_xattn_k=wk,
        w_xattn_v=wv,
        gamma_attn=gam,
        theta_q=tq,
        anchor_bank=anchor_bank,
        P_km=P_km,
        phi_mat=phi_mat,
        psi_mat=psi_mat,
        init_state=init_state,
    )


def _materialize_5d_for_v136(inp: dict[str, Any]) -> dict[str, Any]:
    """Build unfused v1.36 5D tensors from v1.37.1.1 4D mixtures + stationary banks."""
    bank_keys = {"aw", "pi_m", "alpha", "phi_mix", "psi_mix", "anchor_bank", "P_km", "phi_mat", "psi_mat"}
    out = {k: v for k, v in inp.items() if k not in bank_keys}
    if inp["v_seq"].dim() == 3:
        out["p_anc"] = torch.einsum("btr,rkd->btkd", inp["aw"], inp["anchor_bank"])
        out["p_cb"] = torch.einsum("btm,mkd->btkd", inp["pi_m"], inp["P_km"])
        out["phi"] = torch.diag_embed(inp["alpha"]) + torch.einsum("btr,rkl->btkl", inp["phi_mix"], inp["phi_mat"])
        out["psi"] = torch.einsum("btr,rkl->btkl", inp["psi_mix"], inp["psi_mat"])
    else:
        out["p_anc"] = torch.einsum("bhtr,hrkd->bhtkd", inp["aw"], inp["anchor_bank"])
        out["p_cb"] = torch.einsum("bhtm,hmkd->bhtkd", inp["pi_m"], inp["P_km"])
        out["phi"] = torch.diag_embed(inp["alpha"]) + torch.einsum("bhtr,hrkl->bhtkl", inp["phi_mix"], inp["phi_mat"])
        out["psi"] = torch.einsum("bhtr,hrkl->bhtkl", inp["psi_mix"], inp["psi_mat"])
    return out


def _dualspeed_preset_params(
    preset_name: str,
    shape_h: tuple[int, ...],
    dev: torch.device,
) -> dict[str, tuple[float, bool]]:
    """Return raw (theta_val, requires_grad) specs for v1.35 dual-speed & standard presets."""
    del shape_h, dev
    if preset_name == "fast_working":
        return {
            "b_open": (0.75, True),
            "theta_C": (math.log(7.00 / (8.0 - 7.00)), False),
            "theta_kappa": (math.log(math.expm1(0.50)), False),
            "b_bar": (-8.00, False),
            "theta_vip": (-20.0, False),
        }
    if preset_name == "slow_archival":
        return {
            "b_open": (0.35, True),
            "theta_C": (math.log(2.25 / (8.0 - 2.25)), False),
            "theta_kappa": (math.log(math.expm1(2.00)), False),
            "b_bar": (0.25, True),
            "theta_vip": (math.log(math.expm1(2.20)), True),
        }
    if preset_name == "standard_archival":
        return {
            "b_open": (0.25, True),
            "theta_C": (math.log(2.50 / (8.0 - 2.50)), False),
            "theta_kappa": (math.log(math.expm1(1.80)), False),
            "b_bar": (0.25, True),
            "theta_vip": (math.log(math.expm1(1.80)), True),
        }
    raise ValueError(f"Unknown preset_name={preset_name}")


def _apply_dualspeed_preset(
    inp: dict[str, Any],
    preset_name: str,
    shape_h: tuple[int, ...],
    dev: torch.device,
) -> dict[str, tuple[float, bool]]:
    spec = _dualspeed_preset_params(preset_name, shape_h, dev)
    for nm, (val, req_grad) in spec.items():
        inp[nm] = torch.full(shape_h, float(val), device=dev, dtype=torch.float32).requires_grad_(req_grad)
    return spec


def _verify_indep_frozen_backward(dev: torch.device, g_cpu: torch.Generator) -> dict[str, Any]:
    """Directly verify PersistentCabinetV137_1Autograd.backward returns None when needs_input_grad[i] is False."""
    class _DirectCtx:
        def __init__(self, needs: tuple[bool, ...]) -> None:
            self.needs_input_grad = needs
            self.saved_tensors: tuple[torch.Tensor, ...] = ()
            self.cfg: dict[str, Any] = {}

        def save_for_backward(self, *tensors: torch.Tensor) -> None:
            self.saved_tensors = tensors

        def mark_non_differentiable(self, *args: Any) -> None:
            del args

    idx_map = {
        "aw": 3, "pi_m": 5, "alpha": 6, "phi_mix": 7, "psi_mix": 8,
        "theta_C": 13, "theta_kappa": 14, "theta_vip": 15, "eta_vip": 16, "b_bar": 17, "b_open": 18,
        "anchor_bank": 42, "P_km": 43, "phi_mat": 44, "psi_mat": 45, "K_anchor": 52,
    }
    probe_configs: list[tuple[str, str | None, tuple[int, ...], float, int]] = [
        ("freeze_theta_C", None, (13,), 1.0, 8),
        ("freeze_theta_kappa", None, (14,), math.exp(-16.0 / 48.0), 8),
        ("freeze_theta_vip", None, (15,), math.exp(-16.0 / 48.0), 8),
        ("freeze_b_bar", None, (17,), 1.0, 8),
        ("freeze_eta_vip", None, (16,), math.exp(-16.0 / 48.0), 8),
        ("freeze_k_anchor", None, (52,), math.exp(-16.0 / 48.0), 8),
        ("freeze_banks", None, (42, 43, 44, 45), math.exp(-16.0 / 48.0), 8),
        ("freeze_mixtures", None, (3, 5, 6, 7, 8), math.exp(-16.0 / 48.0), 8),
        ("freeze_fast_working", "fast_working", (13, 14, 15, 17), math.exp(-16.0 / 48.0), 8),
        ("freeze_slow_archival", "slow_archival", (13, 14), math.exp(-16.0 / 48.0), 8),
        ("freeze_standard_archival", "standard_archival", (13, 14), math.exp(-16.0 / 48.0), 8),
        ("freeze_banks_r10", None, (42, 43, 44, 45), math.exp(-16.0 / 48.0), 10),
        ("freeze_mixtures_r10", None, (3, 5, 6, 7, 8), math.exp(-16.0 / 48.0), 10),
        ("freeze_fast_working_r10", "fast_working", (13, 14, 15, 17), math.exp(-16.0 / 48.0), 10),
    ]
    checked: list[dict[str, Any]] = []
    for label, preset_nm, frozen_indices, fp_val, r_ops_p in probe_configs:
        inp = _make_v137_1_inputs(
            2, 4, 16, dev, g_cpu,
            use_init=True, use_phi0=True, use_occ0=True, use_k_anchor=True, r_ops=r_ops_p,
        )
        if preset_nm is not None:
            _apply_dualspeed_preset(inp, preset_nm, (4,), dev)
        else:
            for nm, idx in idx_map.items():
                if idx in frozen_indices:
                    with torch.no_grad():
                        inp[nm] = (inp[nm] + 0.0).requires_grad_(False)

        el0, mu0, lam0, vp0, jp0, st0 = inp["init_state"]
        args = (
            inp["v_seq"], inp["v0_seq"], inp["erase_logit"],
            inp["aw"], inp["c_cb"], inp["pi_m"], inp["alpha"], inp["phi_mix"], inp["psi_mix"], inp["route_lie"],
            inp["z_patron"], inp["z_vip"], inp["z_turn"],
            inp["theta_C"], inp["theta_kappa"], inp["theta_vip"],
            inp["eta_vip"], inp["b_bar"], inp["b_open"],
            inp["k_t"], inp["q_t"], inp["v_t"], inp["z_slot"], inp["z_read"],
            inp["theta_rho"], inp["kappa_ptr"], inp["gamma_t"], inp["u_slot"], inp["W_kv2lie"],
            inp["K_mem_0"], inp["V_mem_0"], inp["phi_0"], inp["occ_0"],
            inp["a_raw_override"], inp["valid_blk"],
            inp["torus_theta"], inp["g_roots"], inp["w_xattn_q"], inp["w_xattn_k"],
            inp["w_xattn_v"], inp["gamma_attn"], inp["theta_q"],
            inp["anchor_bank"], inp["P_km"], inp["phi_mat"], inp["psi_mat"],
            el0, mu0, lam0, vp0, jp0, st0,
            inp["K_anchor"],
            0.3, 0.30, 0.02, 1.0, float(fp_val), 16, True,
        )
        needs = tuple(
            bool(isinstance(a, torch.Tensor) and a.requires_grad)
            for a in args
        )
        for idx in frozen_indices:
            assert not needs[idx], f"{label}: expected needs[{idx}]==False"
        ctx = _DirectCtx(needs)
        with torch.no_grad():
            outs = PersistentCabinetV137_1Autograd.forward(ctx, *args)
            assert all(bool(torch.isfinite(x).all()) for x in outs[:13]), f"{label}: non-finite forward"
            assert bool((outs[5] >= 0.0).all() and (outs[5] < 1.0).all()), f"{label}: occ_T out of [0, 1)"
            d_outs = [
                (0.25 * torch.randn(outs[i].shape, generator=g_cpu)).to(dev) if i < 13 else None
                for i in range(19)
            ]
            grads = PersistentCabinetV137_1Autograd.backward(ctx, *d_outs)
        assert len(grads) == len(args)
        for idx in (3, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18, 42, 43, 44, 45, 52):
            if idx in frozen_indices:
                assert grads[idx] is None, f"{label}: expected None grad at idx {idx}"
            else:
                assert grads[idx] is not None and bool(torch.isfinite(grads[idx]).all()), (
                    f"{label}: expected finite non-None grad at idx {idx}"
                )
        for i, g_t in enumerate(grads):
            if needs[i]:
                assert g_t is not None and bool(torch.isfinite(g_t).all()), f"{label}: non-finite grad idx {i}"
            else:
                assert g_t is None, f"{label}: expected None grad idx {i}"
        checked.append({
            "case": label,
            "rho_persist": float(fp_val),
            "frozen_indices": list(frozen_indices),
            "all_frozen_returned_none": True,
            "all_trainable_finite": True,
        })
    return {"passed": True, "cases": checked}


def _verify_spd8_pack_unpack_and_segmented(dev: torch.device, g_cpu: torch.Generator) -> dict[str, Any]:
    """Verify Upgrade 3 lossless 36-float upper-tri SPD packing/unpacking & segmented prefix/choices parity."""
    assert O1_BYTES_PER_HEAD == 2004
    assert compute_o1_state_bytes_v137_1(1, 1) == 2004
    assert compute_o1_state_bytes_v137_1(4, 2) == 2004 * 8

    # 1. Exact unpack(pack(Lambda_sym)) == Lambda_sym (0.0) across shapes & dtypes + explicit order check
    worst_sym_diff = 0.0
    for dt in (torch.float32, torch.float64):
        lm = 0.25 * torch.randn(2, 4, K_STAGES, K_STAGES, generator=g_cpu)
        lam_spd_raw = (lm @ lm.transpose(-1, -2) + 0.35 * torch.eye(K_STAGES)).to(device=dev, dtype=dt)
        lam_spd = 0.5 * (lam_spd_raw + lam_spd_raw.transpose(-1, -2))
        packed_spd = pack_spd8_upper(lam_spd)
        assert tuple(packed_spd.shape) == (2, 4, 36)
        assert packed_spd.element_size() * packed_spd.numel() == (2 * 4 * 144 if dt == torch.float32 else 2 * 4 * 288)
        expected_utri = torch.stack(
            [lam_spd[..., i, j] for i in range(K_STAGES) for j in range(i, K_STAGES)],
            dim=-1,
        )
        order_diff = float(torch.amax((packed_spd - expected_utri).abs()).item())
        assert order_diff == 0.0, f"pack_spd8_upper order mismatch ({dt}): {order_diff}"
        rt_spd = unpack_spd8_upper(packed_spd)
        diff_8x8 = float(torch.amax((rt_spd - lam_spd).abs()).item())
        assert diff_8x8 == 0.0, f"unpack(pack(Lambda_sym)) diff ({dt}): {diff_8x8}"
        rt_64 = unpack_spd8_upper(pack_spd8_upper(lam_spd.reshape(2, 4, 64)))
        diff_64 = float(torch.amax((rt_64 - lam_spd).abs()).item())
        assert diff_64 == 0.0, f"unpack(pack(Lambda_sym[64])) diff ({dt}): {diff_64}"
        raw_2d = torch.randn(K_STAGES, K_STAGES, generator=g_cpu, dtype=dt).to(dev)
        sym_2d = 0.5 * (raw_2d + raw_2d.transpose(-1, -2))
        diff_2d = float(torch.amax((unpack_spd8_upper(pack_spd8_upper(sym_2d)) - sym_2d).abs()).item())
        assert diff_2d == 0.0, f"2D unpack(pack(sym_2d)) diff ({dt}): {diff_2d}"
        worst_sym_diff = sorted([worst_sym_diff, order_diff, diff_8x8, diff_64, diff_2d])[-1]

    # 2. Autograd parity & repeat determinism through pack_spd8_upper / unpack_spd8_upper
    x_leaf = torch.randn(2, 4, K_STAGES, K_STAGES, device=dev, dtype=torch.float32, requires_grad=True)
    x_sym = 0.5 * (x_leaf + x_leaf.transpose(-1, -2))
    w_rt = (0.3 * torch.randn(2, 4, K_STAGES, K_STAGES, generator=g_cpu)).to(dev)
    rt_grad_out = unpack_spd8_upper(pack_spd8_upper(x_sym))
    g_rt1, = torch.autograd.grad((rt_grad_out * w_rt).sum(), (x_leaf,), retain_graph=True)
    g_rt2, = torch.autograd.grad((rt_grad_out * w_rt).sum(), (x_leaf,), retain_graph=True)
    g_dir, = torch.autograd.grad((x_sym * w_rt).sum(), (x_leaf,))
    helper_grad_rep = float(torch.amax((g_rt1 - g_rt2).abs()).item())
    helper_grad_dir = float(torch.amax((g_rt1 - g_dir).abs()).item())
    assert helper_grad_rep == 0.0, f"pack/unpack grad repeat_diff={helper_grad_rep}"
    assert helper_grad_dir == 0.0, f"pack/unpack grad dir_diff={helper_grad_dir}"

    # 3. Segmented encode_prefix (T1=16) -> score_choices (T2=8) parity across rho_persist={1.0, exp(-16/48)}
    rho_fade = math.exp(-16.0 / 48.0)
    seq_keys = {
        "v_seq", "v0_seq", "erase_logit", "aw", "c_cb", "pi_m", "alpha", "phi_mix", "psi_mix",
        "route_lie", "z_patron", "z_vip", "z_turn", "k_t", "q_t", "v_t",
        "z_slot", "z_read", "gamma_t", "u_slot",
    }

    def _slice_seg(inp_d: dict[str, Any], s0: int, s1: int) -> dict[str, Any]:
        out_d = dict(inp_d)
        for k_nm in seq_keys:
            out_d[k_nm] = inp_d[k_nm][:, :, s0:s1]
        out_d["valid_blk"] = inp_d["valid_blk"][:, s0:s1]
        if inp_d["a_raw_override"] is not None:
            out_d["a_raw_override"] = inp_d["a_raw_override"][:, :, s0:s1]
        return out_d

    seg_cases: list[dict[str, Any]] = []
    worst_lam_asym = 0.0
    worst_seg_fwd = 0.0
    worst_seg_grad = 0.0
    worst_full_fwd = 0.0
    worst_full_grad = 0.0
    for fp_val in (1.0, rho_fade):
        g_seg = torch.Generator(device="cpu").manual_seed(42000 + int(fp_val * 1000))
        inp_full = _make_v137_1_inputs(
            2, 4, 24, dev, g_seg,
            use_init=True, use_phi0=True, use_occ0=True,
            seq_kv_params=True, broadcast_kv0=False, use_k_anchor=True,
        )
        full_out = persistent_cabinet_v137_1_autograd(**inp_full, ckpt_stride=16, rho_persist=fp_val)
        inp_p1 = _slice_seg(inp_full, 0, 16)
        seg1 = persistent_cabinet_v137_1_autograd(**inp_p1, ckpt_stride=16, rho_persist=fp_val)

        lam1 = seg1[10]
        lam1_asym = float(torch.amax((lam1 - lam1.transpose(-1, -2)).abs()).item())
        assert lam1_asym == 0.0, f"fp={fp_val} CUDA lam_T asym={lam1_asym}"
        lam1_utri = pack_spd8_upper(lam1)
        lam1_rt = unpack_spd8_upper(lam1_utri)
        lam1_rt_diff = float(torch.amax((lam1_rt - lam1).abs()).item())
        assert lam1_rt_diff == 0.0, f"fp={fp_val} lam1 roundtrip diff={lam1_rt_diff}"

        packed_state_bytes_per_head = (
            seg1[4].numel() * seg1[4].element_size()
            + seg1[5].numel() * seg1[5].element_size()
            + seg1[6].numel() * seg1[6].element_size()
            + seg1[7].numel() * seg1[7].element_size()
            + seg1[8].numel() * seg1[8].element_size()
            + seg1[9].numel() * seg1[9].element_size()
            + lam1_utri.numel() * lam1_utri.element_size()
        ) // (2 * 4)
        assert packed_state_bytes_per_head == O1_BYTES_PER_HEAD

        inp_p2_unpacked = _slice_seg(inp_full, 16, 24)
        inp_p2_unpacked["phi_0"] = seg1[4]
        inp_p2_unpacked["occ_0"] = seg1[5]
        inp_p2_unpacked["K_mem_0"] = seg1[6]
        inp_p2_unpacked["V_mem_0"] = seg1[7]
        inp_p2_unpacked["init_state"] = (seg1[8], seg1[9], lam1, seg1[11], seg1[12], seg1[13])

        inp_p2_explicit = dict(inp_p2_unpacked)
        inp_p2_explicit["init_state"] = (seg1[8], seg1[9], lam1_rt, seg1[11], seg1[12], seg1[13])

        inp_p2_direct = dict(inp_p2_unpacked)
        inp_p2_direct["init_state"] = (seg1[8], seg1[9], lam1_utri, seg1[11], seg1[12], seg1[13])

        seg2_unp = persistent_cabinet_v137_1_autograd(**inp_p2_unpacked, ckpt_stride=16, rho_persist=fp_val)
        seg2_exp = persistent_cabinet_v137_1_autograd(**inp_p2_explicit, ckpt_stride=16, rho_persist=fp_val)
        seg2_dir = persistent_cabinet_v137_1_autograd(**inp_p2_direct, ckpt_stride=16, rho_persist=fp_val)

        diff_idx = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
        seg_fwd_exp = sorted([float(torch.amax((seg2_exp[i] - seg2_unp[i]).abs()).item()) for i in diff_idx])[-1]
        seg_fwd_dir = sorted([float(torch.amax((seg2_dir[i] - seg2_unp[i]).abs()).item()) for i in diff_idx])[-1]
        seg_fwd_top = sorted([seg_fwd_exp, seg_fwd_dir])[-1]
        assert seg_fwd_top <= 1e-6, f"fp={fp_val} segmented pack/unpack fwd diff={seg_fwd_top}"

        full_cmp = [
            float(torch.amax((seg2_exp[0] - full_out[0][:, :, 16:24]).abs()).item()),
            float(torch.amax((seg2_exp[1] - full_out[1][:, :, 16:24]).abs()).item()),
            float(torch.amax((seg2_exp[2] - full_out[2][:, :, 16:24]).abs()).item()),
            float(torch.amax((seg2_exp[3] - full_out[3][:, :, 16:24]).abs()).item()),
            *[float(torch.amax((seg2_exp[i] - full_out[i]).abs()).item()) for i in range(4, 13)],
        ]
        full_fwd_top = sorted(full_cmp)[-1]
        assert full_fwd_top <= 1e-6, f"fp={fp_val} full vs segmented-packed fwd diff={full_fwd_top}"

        ws = [(0.2 * torch.randn(seg2_unp[i].shape, generator=g_seg)).to(dev) for i in diff_idx]
        loss_unp = sum((seg2_unp[i] * w).sum() for i, w in zip(diff_idx, ws))
        loss_exp = sum((seg2_exp[i] * w).sum() for i, w in zip(diff_idx, ws))
        loss_dir = sum((seg2_dir[i] * w).sum() for i, w in zip(diff_idx, ws))
        loss_full = (
            (full_out[0][:, :, 16:24] * ws[0]).sum()
            + (full_out[1][:, :, 16:24] * ws[1]).sum()
            + (full_out[2][:, :, 16:24] * ws[2]).sum()
            + (full_out[3][:, :, 16:24] * ws[3]).sum()
            + sum((full_out[i] * ws[idx_i]).sum() for idx_i, i in enumerate(range(4, 13), start=4))
        )

        leaf_names = [
            "v_seq", "v0_seq", "erase_logit", "aw", "c_cb", "pi_m", "alpha", "phi_mix", "psi_mix",
            "route_lie", "z_patron", "z_vip", "z_turn",
            "theta_C", "theta_kappa", "theta_vip", "eta_vip", "b_bar", "b_open",
            "k_t", "q_t", "v_t", "z_slot", "z_read",
            "theta_rho", "kappa_ptr", "gamma_t", "u_slot", "W_kv2lie",
            "K_mem_0", "V_mem_0", "K_anchor", "phi_0", "occ_0",
            "torus_theta", "g_roots", "w_xattn_q", "w_xattn_k", "w_xattn_v", "gamma_attn", "theta_q",
            "anchor_bank", "P_km", "phi_mat", "psi_mat",
        ]
        el0, mu0, lam0, vp0, jp0, _ = inp_full["init_state"]
        leaf_tensors = [inp_full[nm] for nm in leaf_names] + [el0, mu0, lam0, vp0, jp0]

        gr_unp = torch.autograd.grad(loss_unp, leaf_tensors, retain_graph=True)
        gr_exp = torch.autograd.grad(loss_exp, leaf_tensors, retain_graph=True)
        gr_dir = torch.autograd.grad(loss_dir, leaf_tensors)
        gr_full = torch.autograd.grad(loss_full, leaf_tensors)

        seg_grad_exp = sorted([float(torch.amax((a - b_g).abs()).item()) for a, b_g in zip(gr_exp, gr_unp)])[-1]
        seg_grad_dir = sorted([float(torch.amax((a - b_g).abs()).item()) for a, b_g in zip(gr_dir, gr_unp)])[-1]
        seg_grad_top = sorted([seg_grad_exp, seg_grad_dir])[-1]
        assert seg_grad_top <= 1e-6, f"fp={fp_val} segmented pack/unpack grad diff={seg_grad_top}"

        full_grad_rel = 0.0
        for g_seg_t, g_full_t in zip(gr_exp, gr_full):
            abs_d, rel_n, cos_v, rn = _grad_metrics(g_full_t, g_seg_t)
            if rn >= 1e-3:
                if rel_n > full_grad_rel:
                    full_grad_rel = rel_n
                assert cos_v >= 0.9999999, f"fp={fp_val} full vs seg grad cos={cos_v}"
            else:
                assert abs_d <= 1e-6, f"fp={fp_val} full vs seg near-zero grad diff={abs_d}"
        assert full_grad_rel <= 1e-5, f"fp={fp_val} full vs seg rel_grad={full_grad_rel}"

        worst_lam_asym = sorted([worst_lam_asym, lam1_asym])[-1]
        worst_seg_fwd = sorted([worst_seg_fwd, seg_fwd_top])[-1]
        worst_seg_grad = sorted([worst_seg_grad, seg_grad_top])[-1]
        worst_full_fwd = sorted([worst_full_fwd, full_fwd_top])[-1]
        worst_full_grad = sorted([worst_full_grad, full_grad_rel])[-1]
        seg_cases.append({
            "rho_persist": float(fp_val),
            "packed_bytes_per_head": packed_state_bytes_per_head,
            "lam_t_asym": lam1_asym,
            "lam1_roundtrip_diff": lam1_rt_diff,
            "seg_pack_vs_unpack_fwd_diff": seg_fwd_top,
            "seg_pack_vs_unpack_grad_diff": seg_grad_top,
            "full_vs_seg_fwd_diff": full_fwd_top,
            "full_vs_seg_rel_grad": full_grad_rel,
        })

    return {
        "passed": True,
        "o1_bytes_per_head": O1_BYTES_PER_HEAD,
        "pack_unpack_sym_max_diff": worst_sym_diff,
        "helper_grad_repeat_diff": helper_grad_rep,
        "helper_grad_dir_diff": helper_grad_dir,
        "lam_t_asym_max": worst_lam_asym,
        "seg_pack_fwd_diff": worst_seg_fwd,
        "seg_pack_grad_diff": worst_seg_grad,
        "full_vs_seg_fwd_diff": worst_full_fwd,
        "full_vs_seg_rel_grad": worst_full_grad,
        "cases": seg_cases,
    }


def _load_v136_autograd_for_cross_check() -> Any:
    """Import persistent_cabinet_v136_autograd from sibling v1.36 worktree for Phase 1A cross-check."""
    import importlib.util
    import sys

    v136_py = (
        pathlib.Path(__file__).resolve().parents[3]
        / "v1.36-dualspeed-2004b-10m-scaling"
        / "python"
        / "imm_kernels"
        / "persistent_cabinet_v136_cuda.py"
    )
    if not v136_py.exists():
        raise FileNotFoundError(f"Missing sibling v1.36 kernel at {v136_py}")
    mod_name = "imm_kernels.persistent_cabinet_v136_cuda"
    if mod_name in sys.modules:
        return sys.modules[mod_name].persistent_cabinet_v136_autograd
    spec = importlib.util.spec_from_file_location(mod_name, str(v136_py))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod.persistent_cabinet_v136_autograd


def _verify_v137_1_vs_v136_parity(dev: torch.device) -> dict[str, Any]:
    """Cross-check fused v1.37.1.1 autograd against unfused v1.36 autograd across r_ops in {8, 10} and rho_persist={1.0, exp(-16/48)}."""
    persistent_cabinet_v136_autograd = _load_v136_autograd_for_cross_check()
    rho_fade = math.exp(-16.0 / 48.0)
    cross_cases = [
        (2, None, 20, 16, True, True, True, True, False, True),
        (2, 4, 24, 16, True, True, True, True, False, True),
        (2, 2, 32, 8, False, True, True, False, True, True),
    ]
    records: list[dict[str, Any]] = []
    worst_fwd_all = 0.0
    worst_rel_all = 0.0
    min_cos_all = 1.0
    by_rops: dict[int, dict[str, float]] = {
        8: {"max_fwd": 0.0, "max_rel_grad": 0.0, "min_cos": 1.0},
        10: {"max_fwd": 0.0, "max_rel_grad": 0.0, "min_cos": 1.0},
    }
    for r_ops in (8, 10):
        for fp_val in (1.0, rho_fade):
            for b, h_spec, t_len, c_st, use_init, use_p0, use_o0, seq_kv, use_araw, use_ka in cross_cases:
                h_id = 0 if h_spec is None else h_spec
                g_cc = torch.Generator(device="cpu").manual_seed(
                    51000 + r_ops * 1000 + b * 100 + h_id * 17 + t_len + c_st + int(fp_val * 100)
                )
                inp137 = _make_v137_1_inputs(
                    b, h_spec, t_len, dev, g_cc,
                    use_init=use_init, use_phi0=use_p0, use_occ0=use_o0,
                    seq_kv_params=seq_kv, broadcast_kv0=False,
                    use_a_raw_override=use_araw, use_k_anchor=use_ka, r_ops=r_ops,
                )
                inp136 = _materialize_5d_for_v136(inp137)

                out137 = persistent_cabinet_v137_1_autograd(**inp137, ckpt_stride=c_st, rho_persist=fp_val)
                out136 = persistent_cabinet_v136_autograd(**inp136, ckpt_stride=c_st, rho_persist=fp_val)

                diff_idx = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
                telem_idx = (14, 15, 16, 17, 18)
                fwd_diff = sorted([float(torch.amax((out137[i] - out136[i]).abs()).item()) for i in diff_idx])[-1]
                telem_diff = sorted([float(torch.amax((out137[i] - out136[i]).abs()).item()) for i in telem_idx])[-1]
                assert bool(torch.equal(out137[13], out136[13]))
                assert fwd_diff <= 1e-5, f"v137_1 vs v136 r_ops={r_ops} fp={fp_val} fwd_diff={fwd_diff}"
                assert telem_diff <= 1e-5, f"v137_1 vs v136 r_ops={r_ops} fp={fp_val} telem_diff={telem_diff}"

                ws = [(0.2 * torch.randn(out137[i].shape, generator=g_cc)).to(dev) for i in diff_idx]
                loss137 = sum((out137[i] * w).sum() for i, w in zip(diff_idx, ws))
                loss136 = sum((out136[i] * w).sum() for i, w in zip(diff_idx, ws))

                names = [
                    "v_seq", "v0_seq", "erase_logit", "aw", "c_cb", "pi_m", "alpha", "phi_mix", "psi_mix",
                    "route_lie", "z_patron", "z_vip", "z_turn",
                    "theta_C", "theta_kappa", "theta_vip", "eta_vip", "b_bar", "b_open",
                    "k_t", "q_t", "v_t", "z_slot", "z_read",
                    "theta_rho", "kappa_ptr", "gamma_t", "u_slot", "W_kv2lie",
                    "K_mem_0", "V_mem_0", "torus_theta", "g_roots",
                    "w_xattn_q", "w_xattn_k", "w_xattn_v", "gamma_attn", "theta_q",
                    "anchor_bank", "P_km", "phi_mat", "psi_mat",
                ]
                if use_araw:
                    for nm_skip in ("z_patron", "theta_C", "theta_kappa", "b_open"):
                        names.remove(nm_skip)
                    names.append("a_raw_override")
                diff_inputs = [inp137[nm] for nm in names]
                if inp137["K_anchor"] is not None:
                    diff_inputs.append(inp137["K_anchor"])
                    names.append("K_anchor")
                if inp137["phi_0"] is not None:
                    diff_inputs.append(inp137["phi_0"])
                    names.append("phi_0")
                if inp137["occ_0"] is not None:
                    diff_inputs.append(inp137["occ_0"])
                    names.append("occ_0")
                if inp137["init_state"] is not None:
                    el0, mu0, lam0, vp0, jp0, _ = inp137["init_state"]
                    diff_inputs += [el0, mu0, lam0, vp0, jp0]
                    names += ["el0", "mu0", "lam0", "vp0", "jp0"]

                gr137 = torch.autograd.grad(loss137, diff_inputs, allow_unused=True)
                gr136 = torch.autograd.grad(loss136, diff_inputs, allow_unused=True)
                worst_rel = 0.0
                worst_cos = 1.0
                worst_nm = ""
                for nm, r_t, g_t in zip(names, gr136, gr137):
                    assert r_t is not None and g_t is not None, f"v137_1 vs v136 Missing grad for {nm}"
                    assert bool(torch.isfinite(g_t).all()), f"v137_1 vs v136 Non-finite grad for {nm}"
                    abs_d, rel_n, cos, rn = _grad_metrics(r_t, g_t)
                    if rn >= 1e-3:
                        if rel_n > worst_rel:
                            worst_rel = rel_n
                            worst_nm = nm
                        if cos < worst_cos:
                            worst_cos = cos
                    else:
                        assert abs_d <= 1e-6, f"v137_1 vs v136 Near-zero grad diff {abs_d} for {nm}"
                assert worst_rel <= 3e-5, f"v137_1 vs v136 r_ops={r_ops} fp={fp_val} worst_rel={worst_rel} ({worst_nm})"
                assert worst_cos >= 0.9999999, f"v137_1 vs v136 r_ops={r_ops} fp={fp_val} worst_cos={worst_cos}"
                worst_fwd_all = sorted([worst_fwd_all, fwd_diff])[-1]
                worst_rel_all = sorted([worst_rel_all, worst_rel])[-1]
                min_cos_all = sorted([min_cos_all, worst_cos])[0]
                by_rops[r_ops]["max_fwd"] = sorted([by_rops[r_ops]["max_fwd"], fwd_diff])[-1]
                by_rops[r_ops]["max_rel_grad"] = sorted([by_rops[r_ops]["max_rel_grad"], worst_rel])[-1]
                by_rops[r_ops]["min_cos"] = sorted([by_rops[r_ops]["min_cos"], worst_cos])[0]
                h_lbl = "3D" if h_spec is None else f"H{h_spec}"
                records.append({
                    "r_ops": r_ops, "rho_persist": fp_val, "B": b, "H": h_lbl, "T": t_len, "C": c_st,
                    "fwd_diff": fwd_diff, "telem_diff": telem_diff,
                    "max_rel_grad": worst_rel, "worst_param": worst_nm, "min_cos": worst_cos,
                })
    return {
        "passed": True,
        "max_fwd": worst_fwd_all,
        "max_rel_grad": worst_rel_all,
        "min_cos": min_cos_all,
        "r8": by_rops[8],
        "r10": by_rops[10],
        "cases": records,
    }


def verify_kernel_parity_v137_1(dev: torch.device | None = None) -> dict[str, Any]:
    """Run full v1.37.1.1 FP64 & v1.36 cross-check parity across rho_persist={1.0, exp(-16/48)}, presets, Upgrade 3, SMEM, AST, and T=2048 checks."""
    enforce_strict_fp32()
    if dev is None:
        dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    g_cpu = torch.Generator(device="cpu").manual_seed(20959)
    rho_fade = math.exp(-16.0 / 48.0)

    ast_res = check_ast_zero_scaffold_v137_1()
    assert ast_res["passed"], f"AST zero-scaffold violations: {ast_res['violations']}"
    assert ast_res["atomicadd_count"] == 0, f"Expected 0 atomicAdd, got {ast_res['atomicadd_count']}"
    smem_attrs = get_kernel_smem_attrs_v137_1(dev)
    assert smem_attrs["fwd_static_smem_bytes"] <= 49152
    assert smem_attrs["bwd_static_smem_bytes"] == 0
    assert smem_attrs["bwd_dynamic_smem_c16"] <= 49152
    assert O1_BYTES_PER_HEAD == 2004
    assert compute_o1_state_bytes_v137_1(4, 2) == 2004 * 8

    rep: dict[str, Any] = {
        "device_name": torch.cuda.get_device_name(dev),
        "capability": list(torch.cuda.get_device_capability(dev)),
        "std_ddof": STD_DDOF,
        "rho_persist_fade": rho_fade,
        "o1_bytes_per_head": O1_BYTES_PER_HEAD,
        "o1_state_bytes_per_head": compute_o1_state_bytes_v137_1(1, 1),
        "o1_state_bytes_h4_l2": compute_o1_state_bytes_v137_1(4, 2),
        "smem": smem_attrs,
        "ast": ast_res,
        "upgrade3_spd8_packing": {},
        "frozen_indep_backward": {},
        "v137_1_vs_v136": {},
        "fp64_parity": [],
        "dualspeed_parity": [],
        "a0_16_fade_decay": {},
        "a0_4096_drift": {},
        "a1e5_4096_drift": {},
        "j2_a1_limit": {},
        "repeat_diff": 0.0,
        "fade_repeat_diff": 0.0,
        "dualspeed_repeat_diff": 0.0,
        "no_grad_ckpt_bytes": -1,
        "latency_t2048": {},
    }

    rep["upgrade3_spd8_packing"] = _verify_spd8_pack_unpack_and_segmented(dev, g_cpu)
    rep["frozen_indep_backward"] = _verify_indep_frozen_backward(dev, g_cpu)
    rep["v137_1_vs_v136"] = _verify_v137_1_vs_v136_parity(dev)

    # 1. Multi-shape B <= 2, T <= 32 FP64 reference parity across r_ops in {8, 10} & rho_persist={1.0, exp(-16/48)}
    cases = [
        (1, None, 16, 16, False, False, False, False, False, False, False),
        (2, 1, 24, 16, True, True, True, True, True, False, True),
        (2, 2, 32, 8, False, True, True, True, False, False, True),
        (2, 4, 32, 16, True, True, True, False, True, False, False),
        (2, 4, 20, 16, True, True, True, True, False, True, True),
    ]
    for r_ops in (8, 10):
        for fp_val in (1.0, rho_fade):
            for b, h_spec, t_len, c_st, use_init, use_p0, use_o0, seq_kv, bcast_kv0, use_araw, use_ka in cases:
                h_id = 0 if h_spec is None else h_spec
                g_case = torch.Generator(device="cpu").manual_seed(
                    20959 + r_ops * 10000 + b * 1000 + t_len * 31 + h_id + c_st + int(use_araw) + int(use_ka) * 7
                )
                inp = _make_v137_1_inputs(
                    b, h_spec, t_len, dev, g_case,
                    use_init=use_init, use_phi0=use_p0, use_occ0=use_o0,
                    seq_kv_params=seq_kv, broadcast_kv0=bcast_kv0,
                    use_a_raw_override=use_araw, use_k_anchor=use_ka, r_ops=r_ops,
                )
                out_ref = eager_reference_v137_1(**inp, rho_persist=fp_val)
                out_cu = persistent_cabinet_v137_1_autograd(**inp, ckpt_stride=c_st, rho_persist=fp_val)

                diff_idx = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
                telem_idx = (14, 15, 16, 17, 18)
                fwd_diffs = [float(torch.amax((out_ref[i].float() - out_cu[i].float()).abs()).item()) for i in diff_idx]
                telem_diff = sorted([float(torch.amax((out_ref[i].float() - out_cu[i].float()).abs()).item()) for i in telem_idx])[-1]
                fwd_diff = sorted(fwd_diffs)[-1]
                lam_t_asym = float(torch.amax((out_cu[10] - out_cu[10].transpose(-1, -2)).abs()).item())
                lam_t_rt_diff = float(torch.amax((unpack_spd8_upper(pack_spd8_upper(out_cu[10])) - out_cu[10]).abs()).item())
                assert lam_t_asym == 0.0, f"r_ops={r_ops} fp={fp_val} CUDA lam_T asym={lam_t_asym}"
                assert lam_t_rt_diff == 0.0, f"r_ops={r_ops} fp={fp_val} CUDA lam_T pack/unpack diff={lam_t_rt_diff}"
                assert bool(torch.equal(out_ref[13], out_cu[13]))
                assert all(bool(torch.isfinite(x).all()) for x in out_cu[:13])
                assert bool((out_cu[5] >= 0.0).all() and (out_cu[5] < 1.0).all()), "occ_T outside [0, 1)"
                assert telem_diff <= 1e-5, f"r_ops={r_ops} fp={fp_val} telem diff={telem_diff}"

                weights = [(0.2 * torch.randn(out_ref[i].shape, generator=g_case)).to(dev) for i in diff_idx]
                loss_ref = sum((out_ref[i] * w).sum() for i, w in zip(diff_idx, weights))
                loss_cu = sum((out_cu[i] * w).sum() for i, w in zip(diff_idx, weights))

                names = [
                    "v_seq", "v0_seq", "erase_logit", "aw", "c_cb", "pi_m", "alpha", "phi_mix", "psi_mix",
                    "route_lie", "z_patron", "z_vip", "z_turn",
                    "theta_C", "theta_kappa", "theta_vip", "eta_vip", "b_bar", "b_open",
                    "k_t", "q_t", "v_t", "z_slot", "z_read",
                    "theta_rho", "kappa_ptr", "gamma_t", "u_slot", "W_kv2lie",
                    "K_mem_0", "V_mem_0", "torus_theta", "g_roots",
                    "w_xattn_q", "w_xattn_k", "w_xattn_v", "gamma_attn", "theta_q",
                    "anchor_bank", "P_km", "phi_mat", "psi_mat",
                ]
                if use_araw:
                    for nm_skip in ("z_patron", "theta_C", "theta_kappa", "b_open"):
                        names.remove(nm_skip)
                    names.append("a_raw_override")
                diff_inputs = [inp[nm] for nm in names]
                if inp["K_anchor"] is not None:
                    diff_inputs.append(inp["K_anchor"])
                    names.append("K_anchor")
                if inp["phi_0"] is not None:
                    diff_inputs.append(inp["phi_0"])
                    names.append("phi_0")
                if inp["occ_0"] is not None:
                    diff_inputs.append(inp["occ_0"])
                    names.append("occ_0")
                if inp["init_state"] is not None:
                    el0, mu0, lam0, vp0, jp0, _ = inp["init_state"]
                    diff_inputs += [el0, mu0, lam0, vp0, jp0]
                    names += ["el0", "mu0", "lam0", "vp0", "jp0"]

                gr_ref = torch.autograd.grad(loss_ref, diff_inputs, allow_unused=True)
                gr_cu = torch.autograd.grad(loss_cu, diff_inputs, allow_unused=True)
                worst_rel = 0.0
                worst_cos = 1.0
                worst_nm = ""
                for nm, r_t, g_t in zip(names, gr_ref, gr_cu):
                    assert r_t is not None and g_t is not None, f"r_ops={r_ops} fp={fp_val} Missing grad for {nm}"
                    assert bool(torch.isfinite(g_t).all()), f"r_ops={r_ops} fp={fp_val} Non-finite grad for {nm}"
                    abs_d, rel_n, cos, rn = _grad_metrics(r_t, g_t)
                    if rn >= 1e-3:
                        if rel_n > worst_rel:
                            worst_rel = rel_n
                            worst_nm = nm
                        if cos < worst_cos:
                            worst_cos = cos
                    else:
                        assert abs_d <= 1e-6, f"r_ops={r_ops} fp={fp_val} Near-zero grad diff {abs_d} for {nm}"

                assert fwd_diff <= 1e-5, f"r_ops={r_ops} fp={fp_val} fwd_diff={fwd_diff}"
                assert worst_rel <= 3e-5, f"r_ops={r_ops} fp={fp_val} worst_rel={worst_rel} ({worst_nm})"
                assert worst_cos >= 0.9999999, f"r_ops={r_ops} fp={fp_val} worst_cos={worst_cos}"
                h_lbl = "3D" if h_spec is None else f"H{h_spec}"
                rep["fp64_parity"].append({
                    "r_ops": r_ops, "rho_persist": fp_val, "B": b, "H": h_lbl, "T": t_len, "C": c_st,
                    "init": use_init, "phi0": use_p0, "occ0": use_o0, "araw_ov": use_araw, "k_anchor": use_ka,
                    "fwd_diff": fwd_diff, "telem_diff": telem_diff,
                    "lam_t_asym": lam_t_asym, "lam_t_rt_diff": lam_t_rt_diff,
                    "max_rel_grad": worst_rel, "worst_param": worst_nm, "min_cos": worst_cos,
                })

    # 1b. Dual-speed v1.37.1.1 frozen preset FP64 parity across r_ops in {8, 10} & rho_persist={1.0, exp(-16/48)}
    ds_cases = [
        (8, "fast_working", 1, None, 24, 8, False, True, True),
        (8, "fast_working", 2, 4, 32, 16, True, True, True),
        (8, "slow_archival", 2, 2, 24, 8, False, True, False),
        (8, "slow_archival", 2, 4, 32, 16, True, True, True),
        (8, "standard_archival", 2, 2, 24, 8, False, True, False),
        (8, "standard_archival", 2, 4, 32, 16, True, True, True),
        (10, "fast_working", 1, None, 24, 8, False, True, True),
        (10, "fast_working", 2, 4, 32, 16, True, True, True),
        (10, "slow_archival", 2, 4, 32, 16, True, True, True),
        (10, "standard_archival", 2, 4, 32, 16, True, True, True),
    ]
    ds_repeat_worst = 0.0
    for fp_val in (1.0, rho_fade):
        for r_ops, preset_nm, b, h_spec, t_len, c_st, use_init, use_p0, use_o0 in ds_cases:
            h_id = 0 if h_spec is None else h_spec
            shape_h = () if h_spec is None else (h_spec,)
            g_ds = torch.Generator(device="cpu").manual_seed(31000 + r_ops * 10000 + b * 100 + t_len * 7 + h_id + c_st)
            inp = _make_v137_1_inputs(
                b, h_spec, t_len, dev, g_ds,
                use_init=use_init, use_phi0=use_p0, use_occ0=use_o0,
                seq_kv_params=True, broadcast_kv0=False, use_k_anchor=True, r_ops=r_ops,
            )
            preset_spec = _apply_dualspeed_preset(inp, preset_nm, shape_h, dev)

            out_ref = eager_reference_v137_1(**inp, rho_persist=fp_val)
            out_cu = persistent_cabinet_v137_1_autograd(**inp, ckpt_stride=c_st, rho_persist=fp_val)
            diff_idx = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
            telem_idx = (14, 15, 16, 17, 18)
            fwd_diffs = [float(torch.amax((out_ref[i].float() - out_cu[i].float()).abs()).item()) for i in diff_idx]
            telem_diff = sorted([float(torch.amax((out_ref[i].float() - out_cu[i].float()).abs()).item()) for i in telem_idx])[-1]
            fwd_diff = sorted(fwd_diffs)[-1]
            assert bool(torch.equal(out_ref[13], out_cu[13]))
            assert all(bool(torch.isfinite(x).all()) for x in out_cu[:13]), f"{preset_nm}: non-finite forward"
            assert all(bool(torch.isfinite(out_cu[i]).all()) for i in telem_idx), f"{preset_nm}: non-finite telemetry"
            assert bool((out_cu[5] >= 0.0).all() and (out_cu[5] < 1.0).all()), f"{preset_nm}: occ_T outside [0, 1)"
            assert telem_diff <= 1e-5, f"{preset_nm} fp={fp_val} telem diff={telem_diff}"

            weights = [(0.2 * torch.randn(out_ref[i].shape, generator=g_ds)).to(dev) for i in diff_idx]
            loss_ref = sum((out_ref[i] * w).sum() for i, w in zip(diff_idx, weights))
            loss_cu = sum((out_cu[i] * w).sum() for i, w in zip(diff_idx, weights))

            names = [
                "v_seq", "v0_seq", "erase_logit", "aw", "c_cb", "pi_m", "alpha", "phi_mix", "psi_mix",
                "route_lie", "z_patron", "z_vip", "z_turn",
                "theta_C", "theta_kappa", "theta_vip", "eta_vip", "b_bar", "b_open",
                "k_t", "q_t", "v_t", "z_slot", "z_read",
                "theta_rho", "kappa_ptr", "gamma_t", "u_slot", "W_kv2lie",
                "K_mem_0", "V_mem_0", "K_anchor", "torus_theta", "g_roots",
                "w_xattn_q", "w_xattn_k", "w_xattn_v", "gamma_attn", "theta_q",
                "anchor_bank", "P_km", "phi_mat", "psi_mat",
            ]
            for nm_p, (_, req_g) in preset_spec.items():
                if not req_g:
                    names.remove(nm_p)
            diff_inputs = [inp[nm] for nm in names]
            if inp["phi_0"] is not None:
                diff_inputs.append(inp["phi_0"])
                names.append("phi_0")
            if inp["occ_0"] is not None:
                diff_inputs.append(inp["occ_0"])
                names.append("occ_0")
            if inp["init_state"] is not None:
                el0, mu0, lam0, vp0, jp0, _ = inp["init_state"]
                diff_inputs += [el0, mu0, lam0, vp0, jp0]
                names += ["el0", "mu0", "lam0", "vp0", "jp0"]

            gr_ref = torch.autograd.grad(loss_ref, diff_inputs, allow_unused=True)
            gr_cu_1 = torch.autograd.grad(loss_cu, diff_inputs, retain_graph=True, allow_unused=True)
            gr_cu_2 = torch.autograd.grad(loss_cu, diff_inputs, allow_unused=True)
            ds_rep = sorted([float(torch.amax((a - b_g).abs()).item()) for a, b_g in zip(gr_cu_1, gr_cu_2)])[-1]
            assert ds_rep == 0.0, f"{preset_nm} fp={fp_val} repeat_diff={ds_rep}"
            if ds_rep > ds_repeat_worst:
                ds_repeat_worst = ds_rep

            worst_rel = 0.0
            worst_cos = 1.0
            worst_nm = ""
            for nm, r_t, g_t in zip(names, gr_ref, gr_cu_1):
                assert r_t is not None and g_t is not None, f"{preset_nm}: Missing grad for {nm}"
                assert bool(torch.isfinite(g_t).all()), f"{preset_nm}: Non-finite grad for {nm}"
                abs_d, rel_n, cos, rn = _grad_metrics(r_t, g_t)
                if rn >= 1e-3:
                    if rel_n > worst_rel:
                        worst_rel = rel_n
                        worst_nm = nm
                    if cos < worst_cos:
                        worst_cos = cos
                else:
                    assert abs_d <= 1e-6, f"{preset_nm}: Near-zero grad diff {abs_d} for {nm}"

            assert fwd_diff <= 1e-5, f"{preset_nm} fp={fp_val} fwd_diff={fwd_diff}"
            assert worst_rel <= 3e-5, f"{preset_nm} fp={fp_val} worst_rel={worst_rel} ({worst_nm})"
            assert worst_cos >= 0.9999999, f"{preset_nm} fp={fp_val} worst_cos={worst_cos}"
            h_lbl = "3D" if h_spec is None else f"H{h_spec}"
            rep["dualspeed_parity"].append({
                "r_ops": r_ops,
                "preset": preset_nm,
                "rho_persist": fp_val,
                "b_open_init": float(preset_spec["b_open"][0]),
                "frozen_params": [nm for nm, (_, rg) in preset_spec.items() if not rg],
                "B": b, "H": h_lbl, "T": t_len, "C": c_st, "init": use_init,
                "fwd_diff": fwd_diff, "telem_diff": telem_diff,
                "max_rel_grad": worst_rel, "worst_param": worst_nm, "min_cos": worst_cos,
                "repeat_diff": ds_rep,
            })
    rep["dualspeed_repeat_diff"] = ds_repeat_worst

    # 2. 16-step a=0 decay >=99.0% & min_eig >= 0.30 at rho_persist=exp(-16/48)
    inp_fade16 = _make_v137_1_inputs(
        2, 4, 16, dev, g_cpu,
        use_init=True, use_phi0=True, use_occ0=True,
        a_raw_const=0.0, started_val=True, all_valid=True, use_k_anchor=True,
    )
    with torch.no_grad():
        out_fade16 = persistent_cabinet_v137_1_autograd(**inp_fade16, rho_persist=rho_fade)
    el0_f, mu0_f, lam0_f, _, _, _ = inp_fade16["init_state"]
    sym_lam0_f = 0.5 * (lam0_f + lam0_f.transpose(-1, -2))
    eye_eq = 0.35 * torch.eye(K_STAGES, device=dev, dtype=torch.float64).view(1, 1, K_STAGES, K_STAGES)
    fade_decays = {
        "occ": 1.0 - float(out_fade16[5].double().norm().item() / inp_fade16["occ_0"].double().norm().item()),
        "V_mem": 1.0 - float(out_fade16[7].double().norm().item() / inp_fade16["V_mem_0"].double().norm().item()),
        "el": 1.0 - float(out_fade16[8].double().norm().item() / el0_f.double().norm().item()),
        "mu": 1.0 - float(out_fade16[9].double().norm().item() / mu0_f.double().norm().item()),
        "lam_excess": 1.0 - float((out_fade16[10].double() - eye_eq).norm().item() / (sym_lam0_f.double() - eye_eq).norm().item()),
    }
    k_dist_before = float((inp_fade16["K_mem_0"].double() - inp_fade16["K_anchor"].double()).norm().item())
    k_dist_after = float((out_fade16[6].double() - inp_fade16["K_anchor"].double()).norm().item())
    fade16_min_decay = sorted(fade_decays.values())[0]
    fade16_min_eig = float(torch.amin(torch.linalg.eigvalsh(out_fade16[10].double())).item())
    fade16_phi_drift = float(torch.amax((out_fade16[4] - inp_fade16["phi_0"]).abs()).item())
    assert fade16_min_decay >= 0.99, f"16-step decay < 99%: {fade_decays}"
    assert fade16_min_eig >= 0.30, f"16-step min_eig < 0.30: {fade16_min_eig}"
    assert fade16_phi_drift == 0.0, f"phi should not fade: {fade16_phi_drift}"
    assert k_dist_after < k_dist_before, f"K_mem did not pull toward K_anchor: {k_dist_after} >= {k_dist_before}"
    assert bool((out_fade16[5] >= 0.0).all() and (out_fade16[5] < 1.0).all())
    rep["a0_16_fade_decay"] = {
        **fade_decays,
        "min_decay": fade16_min_decay,
        "min_eig": fade16_min_eig,
        "phi_drift": fade16_phi_drift,
        "k_anchor_pull_ratio": 1.0 - (k_dist_after / k_dist_before),
    }

    # 2a. a_raw == 0.0 4096-step zero-drift check across all 7 persistent states at rho_persist=1.0
    inp_a0 = _make_v137_1_inputs(
        2, 4, 4096, dev, g_cpu,
        use_init=True, use_phi0=True, use_occ0=True,
        a_raw_const=0.0, started_val=True, all_valid=True, use_k_anchor=True,
    )
    with torch.no_grad():
        out_a0 = persistent_cabinet_v137_1_autograd(**inp_a0, rho_persist=1.0)
    el0, mu0, lam0, _, _, _ = inp_a0["init_state"]
    sym_lam0 = 0.5 * (lam0 + lam0.transpose(-1, -2))
    a0_drifts = {
        "phi": float(torch.amax((out_a0[4] - inp_a0["phi_0"]).abs()).item()),
        "occ": float(torch.amax((out_a0[5] - inp_a0["occ_0"]).abs()).item()),
        "K_mem": float(torch.amax((out_a0[6] - inp_a0["K_mem_0"]).abs()).item()),
        "V_mem": float(torch.amax((out_a0[7] - inp_a0["V_mem_0"]).abs()).item()),
        "el": float(torch.amax((out_a0[8] - el0).abs()).item()),
        "mu": float(torch.amax((out_a0[9] - mu0).abs()).item()),
        "lam": float(torch.amax((out_a0[10] - sym_lam0).abs()).item()),
    }
    a0_max_drift = sorted(a0_drifts.values())[-1]
    a0_min_eig = float(torch.amin(torch.linalg.eigvalsh(out_a0[10].double())).item())
    assert a0_max_drift == 0.0, f"a_raw=0 drift={a0_drifts}"
    assert a0_min_eig >= 0.30
    assert bool((out_a0[5] >= 0.0).all() and (out_a0[5] < 1.0).all())
    rep["a0_4096_drift"] = {**a0_drifts, "max_drift": a0_max_drift, "min_eig": a0_min_eig}

    # 2b. a_raw == 1e-5 4096-step drift check across all 7 persistent states at rho_persist=1.0
    inp_a1e5 = _make_v137_1_inputs(
        2, 4, 4096, dev, g_cpu,
        use_init=True, use_phi0=True, use_occ0=True,
        a_raw_const=1e-5, started_val=True, all_valid=True,
    )
    with torch.no_grad():
        out_a1e5 = persistent_cabinet_v137_1_autograd(**inp_a1e5, rho_persist=1.0)
    el0_e5, mu0_e5, lam0_e5, _, _, _ = inp_a1e5["init_state"]
    sym_lam0_e5 = 0.5 * (lam0_e5 + lam0_e5.transpose(-1, -2))
    a1e5_drifts = {
        "phi": float(torch.amax((out_a1e5[4] - inp_a1e5["phi_0"]).abs()).item()),
        "occ": float(torch.amax((out_a1e5[5] - inp_a1e5["occ_0"]).abs()).item()),
        "K_mem": float(torch.amax((out_a1e5[6] - inp_a1e5["K_mem_0"]).abs()).item()),
        "V_mem": float(torch.amax((out_a1e5[7] - inp_a1e5["V_mem_0"]).abs()).item()),
        "el": float(torch.amax((out_a1e5[8] - el0_e5).abs()).item()),
        "mu": float(torch.amax((out_a1e5[9] - mu0_e5).abs()).item()),
        "lam": float(torch.amax((out_a1e5[10] - sym_lam0_e5).abs()).item()),
    }
    a1e5_max_drift = sorted(a1e5_drifts.values())[-1]
    a1e5_min_eig = float(torch.amin(torch.linalg.eigvalsh(out_a1e5[10].double())).item())
    assert a1e5_max_drift < 1e-4, f"a_raw=1e-5 drift={a1e5_drifts}"
    assert a1e5_min_eig >= 0.30
    assert bool((out_a1e5[5] >= 0.0).all() and (out_a1e5[5] < 1.0).all())
    rep["a1e5_4096_drift"] = {**a1e5_drifts, "max_drift": a1e5_max_drift, "min_eig": a1e5_min_eig}

    # 3. Exact J2 a_raw == 1.0, W_kv2lie == 0, route_lie == [1,0..0] parity vs v1.21 persistent_cabinet_snap_autograd
    g_j2 = torch.Generator(device="cpu").manual_seed(141)
    for use_init_j2 in (False, True):
        inp_j2 = _make_v137_1_inputs(
            2, 4, 32, dev, g_j2,
            use_init=use_init_j2, use_phi0=True, use_occ0=True, a_raw_const=1.0,
            route_first_slot=True, zero_kv2lie=True,
        )
        if use_init_j2:
            el0_raw, mu0, lam0, vp0, jp0, st0 = inp_j2["init_state"]
            el0_tied = torch.cat([mu0.unsqueeze(-2), torch.zeros_like(el0_raw[..., 1:, :])], dim=-2)
            inp_j2["init_state"] = (el0_tied, mu0, lam0, vp0, jp0, st0)
            gb0 = torch.zeros_like(el0_tied)
            dp0 = torch.zeros(2, 4, 8, device=dev)
            dp0[..., 0] = 1.0
            snap_init = (el0_tied, lam0.unsqueeze(2).expand(2, 4, 8, 8, 8).contiguous(), gb0, vp0, jp0, dp0, lam0, st0)
        else:
            snap_init = None

        out_v137_1 = persistent_cabinet_v137_1_autograd(**inp_j2, rho_persist=1.0)
        inp_j2_5d = _materialize_5d_for_v136(inp_j2)
        alpha_dummy = torch.ones_like(inp_j2["erase_logit"])
        beta_ones = torch.ones_like(inp_j2["a_raw_override"])
        out_snap = persistent_cabinet_snap_autograd(
            v_seq=inp_j2_5d["v_seq"],
            v0_seq=inp_j2_5d["v0_seq"],
            alpha=alpha_dummy,
            erase_logit=inp_j2_5d["erase_logit"],
            p_anc=inp_j2_5d["p_anc"],
            route_st=inp_j2_5d["route_lie"],
            valid_blk=inp_j2_5d["valid_blk"],
            torus_theta=inp_j2_5d["torus_theta"],
            g_roots=inp_j2_5d["g_roots"],
            w_xattn_q=inp_j2_5d["w_xattn_q"],
            w_xattn_k=inp_j2_5d["w_xattn_k"],
            w_xattn_v=inp_j2_5d["w_xattn_v"],
            gamma_attn=inp_j2_5d["gamma_attn"],
            theta_q=inp_j2_5d["theta_q"],
            c_cb=inp_j2_5d["c_cb"],
            p_cb=inp_j2_5d["p_cb"],
            phi=inp_j2_5d["phi"],
            psi=inp_j2_5d["psi"],
            beta=beta_ones,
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
        vhat_abs = float(torch.amax((out_v137_1[0] - out_snap[0]).abs()).item())
        mut_abs = float(torch.amax((out_v137_1[9] - out_snap[4][..., 0, :]).abs()).item())
        lam_ref = out_snap[5][..., 0, :, :]
        lam_denom = torch.where(lam_ref.abs() > 1.0, lam_ref.abs(), torch.ones_like(lam_ref))
        lamt_rel = float(torch.amax(((out_v137_1[10] - lam_ref).abs() / lam_denom)).item())
        assert vhat_abs <= 1e-5, f"J2 a=1.0 (init={use_init_j2}) v_hat_seq abs={vhat_abs}"
        assert mut_abs <= 1e-5, f"J2 a=1.0 (init={use_init_j2}) mu_T abs={mut_abs}"
        assert lamt_rel <= 1e-5, f"J2 a=1.0 (init={use_init_j2}) lam_T rel={lamt_rel}"

        j2_pairs = [
            ("v_hat_seq", out_v137_1[0], out_snap[0]),
            ("mu_T", out_v137_1[9], out_snap[4][..., 0, :]),
            ("lam_T", out_v137_1[10], out_snap[5][..., 0, :, :]),
            ("v_prev_T", out_v137_1[11], out_snap[7]),
            ("jac_prev_T", out_v137_1[12], out_snap[8]),
        ]
        j2_ws = [(0.2 * torch.randn(a.shape, generator=g_j2)).to(dev) for _, a, _ in j2_pairs]
        loss_137_j2 = sum((a * w).sum() for (_, a, _), w in zip(j2_pairs, j2_ws))
        loss_snap_j2 = sum((b_t * w).sum() for (_, _, b_t), w in zip(j2_pairs, j2_ws))
        shared_nms = [
            "v_seq", "v0_seq", "erase_logit", "aw", "pi_m", "alpha", "phi_mix", "psi_mix",
            "torus_theta", "g_roots", "w_xattn_q", "w_xattn_k", "w_xattn_v", "gamma_attn", "theta_q",
            "c_cb", "anchor_bank", "P_km", "phi_mat", "psi_mat",
        ]
        shared_inps = [inp_j2[nm] for nm in shared_nms]
        if use_init_j2:
            shared_inps += [mu0, lam0, vp0, jp0]
            shared_nms += ["mu0", "lam0", "vp0", "jp0"]
        g_137 = torch.autograd.grad(loss_137_j2, shared_inps, allow_unused=True)
        g_snap = torch.autograd.grad(loss_snap_j2, shared_inps, allow_unused=True)
        j2_worst_rel = 0.0
        j2_worst_cos = 1.0
        j2_worst_nm = ""
        for nm, g1, g2 in zip(shared_nms, g_137, g_snap):
            assert g1 is not None and g2 is not None, f"Missing grad {nm}"
            _, rel_n, cos, rn = _grad_metrics(g1, g2)
            if rn >= 1e-3 and rel_n > j2_worst_rel:
                j2_worst_rel = rel_n
                j2_worst_nm = nm
            if cos < j2_worst_cos:
                j2_worst_cos = cos
        assert j2_worst_rel <= 1e-5 and j2_worst_cos >= 0.999999, f"J2 rel={j2_worst_rel} ({j2_worst_nm})"
        key_lbl = "with_init" if use_init_j2 else "init_none"
        rep["j2_a1_limit"][key_lbl] = {
            "vhat_abs": vhat_abs, "mut_abs": mut_abs, "lamt_rel": lamt_rel,
            "max_rel_grad": j2_worst_rel, "worst_param": j2_worst_nm, "min_cos": j2_worst_cos,
        }

    # 4. Repeat backward bit-identity (both r_ops in {8, 10} and rho_persist in {1.0, exp(-16/48)}) + no_grad 0 B ckpt delta check
    for r_ops_rep, lbl_prefix in ((8, ""), (10, "r10_")):
        inp_r = _make_v137_1_inputs(2, 4, 32, dev, g_cpu, use_init=True, use_phi0=True, use_occ0=True, use_k_anchor=True, r_ops=r_ops_rep)
        el0, mu0, lam0, vp0, jp0, _ = inp_r["init_state"]
        inps_r = (
            inp_r["v_seq"], inp_r["v0_seq"], inp_r["erase_logit"],
            inp_r["aw"], inp_r["c_cb"], inp_r["pi_m"], inp_r["alpha"], inp_r["phi_mix"], inp_r["psi_mix"], inp_r["route_lie"],
            inp_r["z_patron"], inp_r["z_vip"], inp_r["z_turn"],
            inp_r["theta_C"], inp_r["theta_kappa"], inp_r["theta_vip"],
            inp_r["eta_vip"], inp_r["b_bar"], inp_r["b_open"],
            inp_r["k_t"], inp_r["q_t"], inp_r["v_t"], inp_r["z_slot"], inp_r["z_read"],
            inp_r["theta_rho"], inp_r["kappa_ptr"], inp_r["gamma_t"], inp_r["u_slot"], inp_r["W_kv2lie"],
            inp_r["K_mem_0"], inp_r["V_mem_0"], inp_r["K_anchor"], inp_r["phi_0"], inp_r["occ_0"],
            inp_r["torus_theta"], inp_r["g_roots"], inp_r["w_xattn_q"], inp_r["w_xattn_k"],
            inp_r["w_xattn_v"], inp_r["gamma_attn"], inp_r["theta_q"],
            inp_r["anchor_bank"], inp_r["P_km"], inp_r["phi_mat"], inp_r["psi_mat"],
            el0, mu0, lam0, vp0, jp0,
        )
        for fp_lbl, fp_val in ((f"{lbl_prefix}repeat_diff", 1.0), (f"{lbl_prefix}fade_repeat_diff", rho_fade)):
            o1 = persistent_cabinet_v137_1_autograd(**inp_r, ckpt_stride=16, rho_persist=fp_val)
            wl = torch.randn(o1[0].shape, generator=g_cpu).to(dev)
            wmu = torch.randn(o1[1].shape, generator=g_cpu).to(dev)
            loss_rep = (
                (o1[0] * wl).sum()
                + (o1[1] * wmu).sum()
                + (o1[2] * wmu).sum()
                + (o1[3] * wl).sum()
                + o1[4].sum()
                + o1[5].sum()
                + o1[6].sum()
                + o1[7].sum()
                + o1[8].sum()
            )
            g1 = torch.autograd.grad(loss_rep, inps_r, retain_graph=True)
            g2 = torch.autograd.grad(loss_rep, inps_r)
            rep_diff = sorted([float(torch.amax((a - b_g).abs()).item()) for a, b_g in zip(g1, g2)])[-1]
            assert rep_diff == 0.0, f"{fp_lbl}={rep_diff}"
            rep[fp_lbl] = rep_diff

    ng_peak: dict[str, int] = {}
    with torch.no_grad():
        inp_ng = _make_v137_1_inputs(4, 4, 1024, dev, g_cpu, use_init=False, r_ops=10)
        _ = persistent_cabinet_v137_1_autograd(**inp_ng, ckpt_stride=8, rho_persist=rho_fade)
        torch.cuda.synchronize(dev)
        for c_st in (8, 32):
            torch.cuda.reset_peak_memory_stats(dev)
            base_ng = torch.cuda.memory_allocated(dev)
            o_ng = persistent_cabinet_v137_1_autograd(**inp_ng, ckpt_stride=c_st, rho_persist=rho_fade)
            torch.cuda.synchronize(dev)
            ng_peak[f"C{c_st}"] = int(torch.cuda.max_memory_allocated(dev) - base_ng)
            del o_ng
    ckpt_delta = ng_peak["C8"] - ng_peak["C32"]
    assert ckpt_delta == 0
    rep["no_grad_ckpt_bytes"] = ckpt_delta

    # 5. T=2048, B=1, H=4, L=2 (2 layers) no_grad throughput for r_ops in {8, 10}
    lat_res: dict[str, float] = {}
    with torch.no_grad():
        for r_ops_lat, key_lat in ((8, "b1_h4_l2_ms_per_q"), (10, "b1_h4_l2_r10_ms_per_q")):
            inp_lat = _make_v137_1_inputs(1, 4, 2048, dev, g_cpu, use_init=False, r_ops=r_ops_lat)
            for _ in range(2):
                _ = persistent_cabinet_v137_1_autograd(**inp_lat, ckpt_stride=16, rho_persist=rho_fade)
                _ = persistent_cabinet_v137_1_autograd(**inp_lat, ckpt_stride=16, rho_persist=rho_fade)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(5):
                _ = persistent_cabinet_v137_1_autograd(**inp_lat, ckpt_stride=16, rho_persist=rho_fade)
                _ = persistent_cabinet_v137_1_autograd(**inp_lat, ckpt_stride=16, rho_persist=rho_fade)
            torch.cuda.synchronize(dev)
            lat_res[key_lat] = (time.perf_counter() - t0) * 1000.0 / 5.0
    rep["latency_t2048"] = lat_res
    return rep


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="both", choices=["cuda:0", "cuda:1", "both"])
    parser.add_argument("--out", default="")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    devs = [torch.device("cuda:0"), torch.device("cuda:1")] if args.device == "both" else [torch.device(args.device)]
    results = {}
    for d in devs:
        nm = args.label if (args.label and len(devs) == 1) else f"cuda:{d.index}"
        res = verify_kernel_parity_v137_1(d)
        results[nm] = res
        all_parity = res["fp64_parity"] + res["dualspeed_parity"]
        r8_parity = [c for c in all_parity if c.get("r_ops", 8) == 8]
        r10_parity = [c for c in all_parity if c.get("r_ops", 8) == 10]
        worst_fwd = sorted([c["fwd_diff"] for c in all_parity])[-1]
        worst_rel = sorted([c["max_rel_grad"] for c in all_parity])[-1]
        min_cos = sorted([c["min_cos"] for c in all_parity])[0]
        r8_fwd = sorted([c["fwd_diff"] for c in r8_parity])[-1]
        r8_rel = sorted([c["max_rel_grad"] for c in r8_parity])[-1]
        r10_fwd = sorted([c["fwd_diff"] for c in r10_parity])[-1]
        r10_rel = sorted([c["max_rel_grad"] for c in r10_parity])[-1]
        ds_fwd = sorted([c["fwd_diff"] for c in res["dualspeed_parity"]])[-1]
        ds_rel = sorted([c["max_rel_grad"] for c in res["dualspeed_parity"]])[-1]
        ds_cos = sorted([c["min_cos"] for c in res["dualspeed_parity"]])[0]
        j2_vhat = sorted([v["vhat_abs"] for v in res["j2_a1_limit"].values()])[-1]
        j2_mut = sorted([v["mut_abs"] for v in res["j2_a1_limit"].values()])[-1]
        j2_lam = sorted([v["lamt_rel"] for v in res["j2_a1_limit"].values()])[-1]
        j2_rel = sorted([v["max_rel_grad"] for v in res["j2_a1_limit"].values()])[-1]
        j2_cos = sorted([v["min_cos"] for v in res["j2_a1_limit"].values()])[0]
        u3 = res["upgrade3_spd8_packing"]
        cc = res["v137_1_vs_v136"]
        print(
            f"[{nm} {res['device_name']} sm={res['capability']}] "
            f"o1_per_head={res['o1_bytes_per_head']}B "
            f"o1_h4_l2={res['o1_state_bytes_h4_l2']}B "
            f"pack_sym_diff={u3['pack_unpack_sym_max_diff']:.1e} "
            f"lam_t_asym={u3['lam_t_asym_max']:.1e} "
            f"seg_pack_fwd={u3['seg_pack_fwd_diff']:.3e} "
            f"seg_pack_grad={u3['seg_pack_grad_diff']:.3e} "
            f"fwd_static_smem={res['smem']['fwd_static_smem_bytes']}B "
            f"bwd_static_smem={res['smem']['bwd_static_smem_bytes']}B "
            f"bwd_dyn_c8={res['smem']['bwd_dynamic_smem_c8']}B "
            f"bwd_dyn_c16={res['smem']['bwd_dynamic_smem_c16']}B "
            f"fwd_max={worst_fwd:.3e} rel_grad={worst_rel:.3e} cos_min={min_cos:.10f} "
            f"r8_fwd={r8_fwd:.3e} r8_rel={r8_rel:.3e} "
            f"r10_fwd={r10_fwd:.3e} r10_rel={r10_rel:.3e} "
            f"v137_1_v136_r8=({cc['r8']['max_fwd']:.3e},{cc['r8']['max_rel_grad']:.3e}) "
            f"v137_1_v136_r10=({cc['r10']['max_fwd']:.3e},{cc['r10']['max_rel_grad']:.3e}) "
            f"v137_1_v136_cos={cc['min_cos']:.10f} "
            f"ds_fwd={ds_fwd:.3e} ds_rel={ds_rel:.3e} ds_cos={ds_cos:.10f} "
            f"frozen_none={res['frozen_indep_backward']['passed']} "
            f"fade16_min_decay={res['a0_16_fade_decay']['min_decay']:.6f} "
            f"fade16_min_eig={res['a0_16_fade_decay']['min_eig']:.6f} "
            f"j2_vhat={j2_vhat:.3e} j2_mu={j2_mut:.3e} j2_lam_rel={j2_lam:.3e} "
            f"j2_rel={j2_rel:.3e} j2_cos={j2_cos:.10f} "
            f"a0_max={res['a0_4096_drift']['max_drift']:.3e} "
            f"a1e5_vmem={res['a1e5_4096_drift']['V_mem']:.3e} "
            f"a1e5_max={res['a1e5_4096_drift']['max_drift']:.3e} "
            f"rep={res['repeat_diff']} r10_rep={res['r10_repeat_diff']} "
            f"fade_rep={res['fade_repeat_diff']} r10_fade_rep={res['r10_fade_repeat_diff']} "
            f"ds_rep={res['dualspeed_repeat_diff']} "
            f"nograd_ckpt={res['no_grad_ckpt_bytes']}B "
            f"T2048_H4L2_r8={res['latency_t2048']['b1_h4_l2_ms_per_q']:.2f}ms/q "
            f"T2048_H4L2_r10={res['latency_t2048']['b1_h4_l2_r10_ms_per_q']:.2f}ms/q "
            f"atomicAdd={res['ast']['atomicadd_count']} "
            f"ast_violations={res['ast']['violation_count']}"
        )
    if args.out:
        out_path = pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {}
        if args.label and out_path.exists():
            payload = json.loads(out_path.read_text(encoding="utf-8"))
        for k, v in results.items():
            payload[k] = v
        out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("SUMMARY_JSON:" + json.dumps({
        k: {
            "device": v["device_name"],
            "o1_bytes_per_head": v["o1_bytes_per_head"],
            "o1_h4_l2": v["o1_state_bytes_h4_l2"],
            "upgrade3_spd8_packing": {
                "pack_unpack_sym_max_diff": v["upgrade3_spd8_packing"]["pack_unpack_sym_max_diff"],
                "lam_t_asym_max": v["upgrade3_spd8_packing"]["lam_t_asym_max"],
                "seg_pack_fwd_diff": v["upgrade3_spd8_packing"]["seg_pack_fwd_diff"],
                "seg_pack_grad_diff": v["upgrade3_spd8_packing"]["seg_pack_grad_diff"],
                "full_vs_seg_fwd_diff": v["upgrade3_spd8_packing"]["full_vs_seg_fwd_diff"],
                "full_vs_seg_rel_grad": v["upgrade3_spd8_packing"]["full_vs_seg_rel_grad"],
            },
            "smem": v["smem"],
            "ast_violations": v["ast"]["violation_count"],
            "atomicadd_count": v["ast"]["atomicadd_count"],
            "frozen_indep_backward": v["frozen_indep_backward"]["passed"],
            "v137_1_vs_v136": {
                "max_fwd": v["v137_1_vs_v136"]["max_fwd"],
                "max_rel_grad": v["v137_1_vs_v136"]["max_rel_grad"],
                "min_cos": v["v137_1_vs_v136"]["min_cos"],
                "r8": v["v137_1_vs_v136"]["r8"],
                "r10": v["v137_1_vs_v136"]["r10"],
            },
            "fp64_max_fwd": sorted([c["fwd_diff"] for c in v["fp64_parity"] + v["dualspeed_parity"]])[-1],
            "fp64_max_rel_grad": sorted([c["max_rel_grad"] for c in v["fp64_parity"] + v["dualspeed_parity"]])[-1],
            "fp64_min_cos": sorted([c["min_cos"] for c in v["fp64_parity"] + v["dualspeed_parity"]])[0],
            "r8_max_fwd": sorted([c["fwd_diff"] for c in v["fp64_parity"] + v["dualspeed_parity"] if c.get("r_ops", 8) == 8])[-1],
            "r8_max_rel_grad": sorted([c["max_rel_grad"] for c in v["fp64_parity"] + v["dualspeed_parity"] if c.get("r_ops", 8) == 8])[-1],
            "r10_max_fwd": sorted([c["fwd_diff"] for c in v["fp64_parity"] + v["dualspeed_parity"] if c.get("r_ops", 8) == 10])[-1],
            "r10_max_rel_grad": sorted([c["max_rel_grad"] for c in v["fp64_parity"] + v["dualspeed_parity"] if c.get("r_ops", 8) == 10])[-1],
            "dualspeed_max_fwd": sorted([c["fwd_diff"] for c in v["dualspeed_parity"]])[-1],
            "dualspeed_max_rel_grad": sorted([c["max_rel_grad"] for c in v["dualspeed_parity"]])[-1],
            "dualspeed_min_cos": sorted([c["min_cos"] for c in v["dualspeed_parity"]])[0],
            "a0_16_fade_decay": v["a0_16_fade_decay"],
            "j2_a1": v["j2_a1_limit"],
            "a0_4096_drift": v["a0_4096_drift"],
            "a1e5_4096_drift": v["a1e5_4096_drift"],
            "repeat_diff": v["repeat_diff"],
            "fade_repeat_diff": v["fade_repeat_diff"],
            "r10_repeat_diff": v["r10_repeat_diff"],
            "r10_fade_repeat_diff": v["r10_fade_repeat_diff"],
            "dualspeed_repeat_diff": v["dualspeed_repeat_diff"],
            "no_grad_ckpt_bytes": v["no_grad_ckpt_bytes"],
            "latency_t2048_ms_per_q": v["latency_t2048"]["b1_h4_l2_ms_per_q"],
            "latency_t2048_r10_ms_per_q": v["latency_t2048"]["b1_h4_l2_r10_ms_per_q"],
        }
        for k, v in results.items()
    }, allow_nan=False))
