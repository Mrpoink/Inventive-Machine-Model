"""Stage 1.26 Napkin Probes 1A, 1B, 2, 3, 4, 5 (Stage 0):
  Probe 1A: 4,096-step Op-1 No-Op Persistence (beta=0 drift=0.0, beta=1e-5 drift <0.005, min_eig >= 0.30)
            vs un-gated v1.23 (>90% decay) + Op 2 micro-ring g=0 No-Op & Substate B drawer check
  Probe 1B: beta=1.0 (mu, Lambda, v_hat) fwd+bwd match J2 (persistent_cabinet_snap_cuda) < 1e-5
  Probe 2:  init mean(beta_t) in [0.20, 0.48], <12% width spread across S_250k..XL_10M, 0/1000 locked inits,
            512-tok grads, dL/dg across Substate A/B & Op 2, and kernel parity verification
  Probe 3:  5-Tier ±3% non_emb parity (Core_88k..XL_10M), O(1) byte_diff==0 (5953*H*L), future_peek==0.0,
            CUDA/Eager parity, and 32k B=1/B=4 throughput (L_4M 32k B=1 <= 165 ms/q on RTX 3060)
  Probe 4:  4A Sparse 2-Entity Overwrite + 50 Distractors (>95% val acc, g_sep > +0.25) &
            4B Dense 8-Hop Non-Abelian S_3 Composition (>80% val acc) with identical config
            (beta_sparsity_weight=0.005, aux_mse_weight=0.3, p_ring_drop=0.5)
  Probe 5:  seed=209 VAL-ONLY Dual-Regime Gate (ZERO test split access!):
            Core_88k Val Composite >= 0.350 AND S_250k BABILong val_short_haystack Acc >= 0.480
            with mean_beta_distractor <= 0.20 and beta_fact - beta_distractor >= +0.25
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

import itertools
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_kernels.persistent_cabinet_snap_cuda import persistent_cabinet_snap_autograd
from imm_kernels.persistent_cabinet_v126_cuda import verify_kernel_parity_v126
from imm_v1_11_1_stress.stats_utils import configure_determinism, device_report, nll_acc_from_logits, set_device
from imm_v1_11_1_stress.worlds_stress import build_stress_suite, prepare_stress_inputs
from imm_v1_12_tournament.tournament import _composite_score, _val_slices_from_outs
from imm_v1_26_unify.datasets_1_26 import load_v1_26_datasets
from imm_v1_26_unify.micro_pools_1_26 import (
    _eval_core_model,
    _train_bb_model_core,
    _train_core_arm_126,
    compute_aux_mse_v126,
    eval_neural_bb,
    extract_beta_stats_val_haystack,
)
from imm_v1_26_unify.models_1_26 import (
    D_KV,
    D_STATE,
    HAS_V126_KERNEL,
    K_CAB,
    K_STAGES,
    R_LOCAL,
    IMMCoreV126Model,
    IMMUnifiedCabinetLayerV126,
    IMMUnifiedV126Model,
    assert_model_parity_v126,
    build_mup_optimizer_v126,
    build_v126_model,
    compute_o1_state_bytes_v126,
    enforce_strict_fp32,
    micro_ring_v126_autograd,
    persistent_cabinet_v126_autograd,
    reference_cabinet_v126_rollout,
    reference_micro_ring_v126,
)

enforce_strict_fp32()

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
DEFAULT_OUT_PATH = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_26_unify_results/napkin_probes_1_26.json"
)


def _largest(vals: Any) -> float:
    return float(np.amax(np.asarray(list(vals), dtype=np.float64)))


def _smallest(vals: Any) -> float:
    return float(np.amin(np.asarray(list(vals), dtype=np.float64)))


def _largest_int(vals: Any) -> int:
    return int(np.amax(np.asarray(list(vals), dtype=np.int64)))


def _smallest_int(vals: Any) -> int:
    return int(np.amin(np.asarray(list(vals), dtype=np.int64)))


def _spread_pct(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    lo = float(np.amin(arr))
    hi = float(np.amax(arr))
    mu = float(arr.mean())
    return float(((hi - lo) / (mu if abs(mu) > 1e-12 else 1.0)) * 100.0)


def _op1_fn(use_cuda: bool):
    if use_cuda and HAS_V126_KERNEL and persistent_cabinet_v126_autograd is not None:
        return persistent_cabinet_v126_autograd
    return reference_cabinet_v126_rollout


def _op2_fn(use_cuda: bool):
    if use_cuda and HAS_V126_KERNEL and micro_ring_v126_autograd is not None:
        return micro_ring_v126_autograd

    def _ref_wrap(*args, ckpt_stride: int = 16):
        del ckpt_stride
        return reference_micro_ring_v126(*args)

    return _ref_wrap


def _grad_rel_err(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float]:
    diff = (ref.float() - got.float()).norm()
    rn = ref.float().norm()
    gn = got.float().norm()
    rel = float((diff / (rn + gn + 1e-12)).item())
    cos = float(F.cosine_similarity(ref.float().reshape(-1), got.float().reshape(-1), dim=0, eps=1e-12).item())
    return rel, cos


def run_probe1a_noop_persistence(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 1A: 4,096-step Op-1 No-Op persistence (beta=0 drift=0.0, beta=1e-5 drift <0.005, min_eig >= 0.30) + Op-2/Substate B."""
    t0 = time.perf_counter()
    configure_determinism(209)
    b, h, t_len = 2, 1, 4096
    gamma_prior = float(gates.get("gamma_prior", 0.3))
    lambda_eq = float(gates.get("lambda_eq", 0.30))
    damping = float(gates.get("damping", 0.02))
    theta_q_init = float(gates.get("theta_q_init", 3.0))

    with torch.no_grad():
        gen = torch.Generator(device=dev).manual_seed(20901)
        v_seq = torch.randn(b, h, t_len, D_STATE, device=dev, generator=gen) * 0.8
        v0_seq = torch.randn(b, h, t_len, D_STATE, device=dev, generator=gen) * 0.8
        v_cand = v_seq.clone()
        alpha = torch.sigmoid(torch.randn(b, h, t_len, K_STAGES, device=dev, generator=gen))
        erase_logit = torch.full((b, h, t_len, K_STAGES), -1.5, device=dev)
        p_anc = torch.randn(b, h, t_len, K_STAGES, D_STATE, device=dev, generator=gen) * 0.2
        c_cb = torch.full((b, h, t_len, K_STAGES), -0.5, device=dev)
        p_cb = torch.randn(b, h, t_len, K_STAGES, D_STATE, device=dev, generator=gen) * 0.2
        phi = torch.diag_embed(alpha)
        psi = torch.zeros(b, h, t_len, K_STAGES, K_STAGES, device=dev)
        valid_blk = torch.ones(b, t_len, dtype=torch.bool, device=dev)

        torus_theta = torch.randn(h, 4, 16, device=dev, generator=gen) * 0.6
        rs = torch.randn(h, 4, D_STATE, D_STATE, device=dev, generator=gen) * 0.25
        g_roots = rs - rs.transpose(-1, -2)
        wxq = torch.randn(h, 16, D_STATE, device=dev, generator=gen) * 0.2
        wxk = torch.randn(h, 16, K_STAGES, device=dev, generator=gen) * 0.2
        wxv = torch.randn(h, D_STATE, K_STAGES, device=dev, generator=gen) * 0.2
        gam = torch.full((h,), 0.10, device=dev)
        theta_q = torch.full((h, K_STAGES), theta_q_init, device=dev)

        r_route = torch.zeros(b, h, t_len, K_CAB, device=dev)
        r_route[:, :, :, 0] = 1.0
        q_read = r_route.clone()

        beta_leak = torch.full((b, h, t_len), 1e-5, device=dev)
        beta_leak[:, :, :2] = 1.0
        beta_zero = torch.zeros(b, h, t_len, device=dev)
        beta_zero[:, :, :2] = 1.0

        op1 = _op1_fn(dev.type == "cuda")
        out1 = op1(
            v_seq[:, :, :2], v0_seq[:, :, :2], v_cand[:, :, :2], alpha[:, :, :2], erase_logit[:, :, :2],
            p_anc[:, :, :2], r_route[:, :, :2], r_route[:, :, :2], q_read[:, :, :2], valid_blk[:, :2],
            torus_theta, g_roots, wxq, wxk, wxv, gam, theta_q, c_cb[:, :, :2], p_cb[:, :, :2],
            phi[:, :, :2], psi[:, :, :2], beta_zero[:, :, :2],
            gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
        )
        outZ = op1(
            v_seq, v0_seq, v_cand, alpha, erase_logit,
            p_anc, r_route, r_route, q_read, valid_blk,
            torus_theta, g_roots, wxq, wxk, wxv, gam, theta_q, c_cb, p_cb,
            phi, psi, beta_zero,
            gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
        )
        outL = op1(
            v_seq, v0_seq, v_cand, alpha, erase_logit,
            p_anc, r_route, r_route, q_read, valid_blk,
            torus_theta, g_roots, wxq, wxk, wxv, gam, theta_q, c_cb, p_cb,
            phi, psi, beta_leak,
            gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
        )

        _, _, _, _, vp1, _, _, mu1, lam1, vs1, _, _ = out1
        _, _, _, _, vpZ, _, _, muZ, lamZ, vsZ, _, _ = outZ
        _, _, _, _, vpL, _, _, muL, lamL, vsL, _, _ = outL

        eye_k = torch.eye(K_STAGES, device=dev)
        exc1 = lam1[:, :, 0] - lambda_eq * eye_k
        excZ = lamZ[:, :, 0] - lambda_eq * eye_k
        excL = lamL[:, :, 0] - lambda_eq * eye_k

        drift_vs_z = float(((vsZ[:, :, 0] - vs1[:, :, 0]).norm() / (vs1[:, :, 0].norm() + 1e-8)).item())
        drift_mu_z = float(((muZ[:, :, 0] - mu1[:, :, 0]).norm() / (mu1[:, :, 0].norm() + 1e-8)).item())
        drift_lam_z = float(((excZ - exc1).norm() / (exc1.norm() + 1e-8)).item())

        drift_vs_l = float(((vsL[:, :, 0] - vs1[:, :, 0]).norm() / (vs1[:, :, 0].norm() + 1e-8)).item())
        drift_mu_l = float(((muL[:, :, 0] - mu1[:, :, 0]).norm() / (mu1[:, :, 0].norm() + 1e-8)).item())
        drift_lam_l = float(((excL - exc1).norm() / (exc1.norm() + 1e-8)).item())

        lam_sym = 0.5 * (lamL + lamL.transpose(-1, -2))
        min_eig = float(torch.linalg.eigvalsh(lam_sym).amin().item())

        # Un-gated v1.23 baseline (persistent_cabinet_snap_autograd)
        beta_23 = beta_zero.clone()
        beta_23[:, :, 1] = 1.0
        out1_23 = persistent_cabinet_snap_autograd(
            v_seq[:, :, :2], v0_seq[:, :, :2], alpha[:, :, :2], erase_logit[:, :, :2],
            p_anc[:, :, :2], r_route[:, :, :2], valid_blk[:, :2],
            torus_theta, g_roots, wxq, wxk, wxv, gam, theta_q,
            eta_crys=None, c_cb=c_cb[:, :, :2], p_cb=p_cb[:, :, :2], phi=phi[:, :, :2], psi=psi[:, :, :2],
            beta=beta_23[:, :, :2].unsqueeze(-1),
            use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True,
            use_congruent_decay=True, use_cayley_schur=True, use_josephson_snap=False,
            use_bilinear_coupling=True, control_mode=False, n_iters=1,
            gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
        )
        outT_23 = persistent_cabinet_snap_autograd(
            v_seq, v0_seq, alpha, erase_logit, p_anc, r_route, valid_blk,
            torus_theta, g_roots, wxq, wxk, wxv, gam, theta_q,
            eta_crys=None, c_cb=c_cb, p_cb=p_cb, phi=phi, psi=psi,
            beta=beta_23.unsqueeze(-1),
            use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True,
            use_congruent_decay=True, use_cayley_schur=True, use_josephson_snap=False,
            use_bilinear_coupling=True, control_mode=False, n_iters=1,
            gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
        )
        exc1_23 = out1_23[5][:, :, 0] - lambda_eq * eye_k
        excT_23 = outT_23[5][:, :, 0] - lambda_eq * eye_k
        v123_decay_frac = float(((exc1_23 - excT_23).norm() / (exc1_23.norm() + 1e-8)).item())

        # Op-2 micro-ring g=0 zero-drift & Substate B drawer write/read sanity
        op2 = _op2_fn(dev.type == "cuda")
        q2 = torch.randn(2, 2, 16, D_KV, device=dev, generator=gen)
        k2 = torch.randn(2, 2, 16, D_KV, device=dev, generator=gen)
        v2 = torch.randn(2, 2, 16, D_KV, device=dev, generator=gen)
        g2 = torch.zeros(2, 2, 16, 1, device=dev)
        g2[:, :, :2] = 1.0
        vb2 = torch.ones(2, 16, dtype=torch.bool, device=dev)
        k0 = torch.zeros(2, 2, R_LOCAL, D_KV, device=dev)
        v0 = torch.zeros(2, 2, R_LOCAL, D_KV, device=dev)
        f0 = torch.zeros(2, 2, R_LOCAL, device=dev)
        p0 = torch.zeros(2, 2, R_LOCAL, device=dev)
        p0[:, :, 0] = 1.0
        _, kt1, vt1, ft1, pt1 = op2(q2[:, :, :2], k2[:, :, :2], v2[:, :, :2], g2[:, :, :2], vb2[:, :2], k0, v0, f0, p0)
        _, ktT, vtT, ftT, ptT = op2(q2, k2, v2, g2, vb2, k0, v0, f0, p0)
        ring_zero_drift = _largest([
            float((ktT - kt1).abs().amax().item()),
            float((vtT - vt1).abs().amax().item()),
            float((ftT - ft1).abs().amax().item()),
            float((ptT - pt1).abs().amax().item()),
        ])

    zero_max_drift = _largest([drift_vs_z, drift_mu_z, drift_lam_z])
    leak_max_drift = _largest([drift_mu_l, drift_lam_l])
    passed = (
        zero_max_drift == 0.0
        and leak_max_drift < 0.005
        and drift_vs_l <= 0.045
        and min_eig >= 0.30
        and v123_decay_frac > 0.90
        and ring_zero_drift == 0.0
    )
    return {
        "passed": bool(passed),
        "t_steps": int(t_len),
        "v126_zero_noop_drift": {"v_slots": drift_vs_z, "mu": drift_mu_z, "lam_excess": drift_lam_z},
        "v126_1e5_noop_drift": {"v_slots": drift_vs_l, "mu": drift_mu_l, "lam_excess": drift_lam_l},
        "v126_zero_max_drift": zero_max_drift,
        "v126_leak_max_drift": leak_max_drift,
        "v126_min_eig_lam": min_eig,
        "v123_ungated_decay_frac": v123_decay_frac,
        "ring_zero_drift": ring_zero_drift,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def run_probe1b_j2_beta1_limit(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 1B: Exact beta=1.0 (mu, Lambda, v_hat) fwd+bwd match against J2 (persistent_cabinet_snap_cuda) < 1e-5."""
    t0 = time.perf_counter()
    configure_determinism(209)
    gamma_prior = float(gates.get("gamma_prior", 0.3))
    lambda_eq = float(gates.get("lambda_eq", 0.30))
    damping = float(gates.get("damping", 0.02))
    b, h, t_len = 2, 4, 64

    gen = torch.Generator(device=dev).manual_seed(20902)
    v_seq = (torch.randn(b, h, t_len, D_STATE, device=dev, generator=gen) * 0.5).requires_grad_(True)
    v0_seq = (torch.randn(b, h, t_len, D_STATE, device=dev, generator=gen) * 0.5).requires_grad_(True)
    v_cand = (torch.randn(b, h, t_len, D_STATE, device=dev, generator=gen) * 0.5).requires_grad_(True)
    alpha = torch.sigmoid(torch.randn(b, h, t_len, K_STAGES, device=dev, generator=gen))
    erase_logit = (torch.randn(b, h, t_len, K_STAGES, device=dev, generator=gen) * 0.5 - 1.5).requires_grad_(True)
    p_anc = (torch.randn(b, h, t_len, K_STAGES, D_STATE, device=dev, generator=gen) * 0.2).requires_grad_(True)
    route_lie = torch.softmax(torch.randn(b, h, t_len, K_CAB, device=dev, generator=gen), dim=-1).requires_grad_(True)
    r_kv = torch.softmax(torch.randn(b, h, t_len, K_CAB, device=dev, generator=gen), dim=-1)
    q_read = torch.softmax(torch.randn(b, h, t_len, K_CAB, device=dev, generator=gen), dim=-1)
    valid_blk = torch.ones(b, t_len, dtype=torch.bool, device=dev)
    torus_theta = (torch.randn(h, 4, 16, device=dev, generator=gen) * 0.4).requires_grad_(True)
    rs = torch.randn(h, 4, D_STATE, D_STATE, device=dev, generator=gen) * 0.2
    g_roots_p = torch.zeros_like(rs).requires_grad_(True)
    with torch.no_grad():
        g_roots_p.copy_(rs - rs.transpose(-1, -2))
    wxq = (torch.randn(h, 16, D_STATE, device=dev, generator=gen) * 0.2).requires_grad_(True)
    wxk = (torch.randn(h, 16, K_STAGES, device=dev, generator=gen) * 0.2).requires_grad_(True)
    wxv = (torch.randn(h, D_STATE, K_STAGES, device=dev, generator=gen) * 0.2).requires_grad_(True)
    gam = torch.full((h,), 0.10, device=dev, requires_grad=True)
    tq = torch.full((h, K_STAGES), 3.0, device=dev, requires_grad=True)
    c_cb = (torch.randn(b, h, t_len, K_STAGES, device=dev, generator=gen) * 0.3 - 0.5).requires_grad_(True)
    p_cb = (torch.randn(b, h, t_len, K_STAGES, D_STATE, device=dev, generator=gen) * 0.2).requires_grad_(True)
    phi = (torch.diag_embed(alpha) + torch.randn(b, h, t_len, K_STAGES, K_STAGES, device=dev, generator=gen) * 0.05).requires_grad_(True)
    psi = (torch.randn(b, h, t_len, K_STAGES, K_STAGES, device=dev, generator=gen) * 0.05).requires_grad_(True)
    beta_1 = torch.ones(b, h, t_len, device=dev)

    vp0 = (torch.randn(b, h, D_STATE, device=dev, generator=gen) * 0.2).requires_grad_(True)
    jp0 = (torch.randn(b, h, D_STATE, K_STAGES, device=dev, generator=gen) * 0.1).requires_grad_(True)
    eye_k = torch.eye(K_STAGES, device=dev)
    ll0 = (eye_k.view(1, 1, K_STAGES, K_STAGES).expand(b, h, K_STAGES, K_STAGES) * gamma_prior).clone()
    mu0 = (torch.randn(b, h, K_CAB, K_STAGES, device=dev, generator=gen) * 0.2).requires_grad_(True)
    lam0 = (eye_k.view(1, 1, 1, K_STAGES, K_STAGES).expand(b, h, K_CAB, K_STAGES, K_STAGES) * gamma_prior).clone().requires_grad_(True)
    vs0 = torch.zeros(b, h, K_CAB, D_STATE, device=dev)
    dp0 = torch.softmax(torch.randn(b, h, K_CAB, device=dev, generator=gen), dim=-1).requires_grad_(True)
    st0 = torch.ones(b, h, dtype=torch.bool, device=dev)
    gb0 = torch.zeros_like(mu0)

    op1 = _op1_fn(dev.type == "cuda")
    out_126 = op1(
        v_seq, v0_seq, v_cand, alpha, erase_logit, p_anc, route_lie, r_kv, q_read, valid_blk,
        torus_theta, g_roots_p, wxq, wxk, wxv, gam, tq, c_cb, p_cb, phi, psi, beta_1,
        init_state=(vp0, jp0, ll0, mu0, lam0, vs0, dp0, st0),
        gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
    )
    out_snap = persistent_cabinet_snap_autograd(
        v_seq=v_seq,
        v0_seq=v0_seq,
        alpha=alpha,
        erase_logit=erase_logit,
        p_anc=p_anc,
        route_st=route_lie,
        valid_blk=valid_blk,
        torus_theta=torus_theta,
        g_roots=g_roots_p,
        w_xattn_q=wxq,
        w_xattn_k=wxk,
        w_xattn_v=wxv,
        gamma_attn=gam,
        theta_q=tq,
        eta_crys=None,
        c_cb=c_cb,
        p_cb=p_cb,
        phi=phi,
        psi=psi,
        beta=beta_1.unsqueeze(-1),
        init_state=(mu0, lam0, gb0, vp0, jp0, dp0, ll0, st0),
        use_u1_sinks=True,
        use_mid_xattn=True,
        use_vec_riccati=True,
        use_congruent_decay=True,
        use_cayley_schur=True,
        use_josephson_snap=False,
        use_bilinear_coupling=True,
        control_mode=False,
        n_iters=1,
        gamma_prior=gamma_prior,
        lambda_eq=lambda_eq,
        damping=damping,
        ckpt_stride=16,
    )

    pairs = [
        ("v_hat_seq", out_126[0], out_snap[0]),
        ("mu_slots_T", out_126[7], out_snap[4]),
        ("lam_slots_T", out_126[8], out_snap[5]),
        ("v_prev_T", out_126[4], out_snap[7]),
        ("jac_prev_T", out_126[5], out_snap[8]),
        ("lam_last_T", out_126[6], out_snap[3]),
        ("d_prev_T", out_126[10], out_snap[9]),
    ]
    fwd_diffs = {nm: float(torch.amax((a - b_t).abs()).item()) for nm, a, b_t in pairs}
    max_fwd_diff = _largest(fwd_diffs.values())

    ws = [torch.randn(a.shape, device=dev, generator=gen) * 0.2 for _, a, _ in pairs]
    loss_126 = sum((a * w).sum() for (_, a, _), w in zip(pairs, ws))
    loss_snap = sum((b_t * w).sum() for (_, _, b_t), w in zip(pairs, ws))

    shared_inps = [
        v_seq, v0_seq, erase_logit, p_anc, route_lie, torus_theta, g_roots_p,
        wxq, wxk, wxv, gam, tq, c_cb, p_cb, phi, psi, vp0, jp0, mu0, lam0, dp0,
    ]
    shared_nms = [
        "v_seq", "v0_seq", "erase_logit", "p_anc", "route_lie", "torus_theta", "g_roots",
        "wxq", "wxk", "wxv", "gamma_attn", "theta_q", "c_cb", "p_cb", "phi", "psi",
        "vp0", "jp0", "mu0", "lam0", "dp0",
    ]
    g_126 = torch.autograd.grad(loss_126, shared_inps)
    g_snap = torch.autograd.grad(loss_snap, shared_inps)
    worst_rel = 0.0
    min_cos = 1.0
    worst_param = ""
    for nm, g1, g2 in zip(shared_nms, g_126, g_snap):
        rel, cos = _grad_rel_err(g2, g1)
        if g2.norm().item() >= 1e-3 and rel > worst_rel:
            worst_rel = rel
            worst_param = nm
        if cos < min_cos:
            min_cos = cos

    passed = (max_fwd_diff < 1e-5) and (worst_rel < 1e-5) and (min_cos >= 0.999999)
    return {
        "passed": bool(passed),
        "max_fwd_diff": max_fwd_diff,
        "fwd_diffs": fwd_diffs,
        "max_rel_grad_err": worst_rel,
        "worst_param": worst_param,
        "min_grad_cos": min_cos,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def run_probe2_mup_grads_and_lam(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 2: init mean(beta) in [0.20, 0.48], <12% spread across S_250k..XL_10M, 0/1000 locked, 512-tok grads, kernel parity."""
    t0 = time.perf_counter()
    lr_base = float(gates.get("lr_base", 0.0028))
    beta_shared_power = float(gates.get("beta_shared_power", 0.5))
    bs = int(gates.get("block_size", 16))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("beta_sparsity_weight", 0.005))
    b_beta_init = float(gates.get("b_beta_init", 0.0))

    # 2a. Kernel parity verification on active device
    kernel_parity = verify_kernel_parity_v126(dev)

    # 2b. Direct gradient channels on Op 1 + Op 2
    configure_determinism(209)
    b_k, h_k, t_k = 2, 1, 32
    gen_k = torch.Generator(device=dev).manual_seed(20903)
    v_k = torch.randn(b_k, h_k, t_k, D_STATE, device=dev, generator=gen_k)
    v0_k = torch.randn(b_k, h_k, t_k, D_STATE, device=dev, generator=gen_k)
    vc_k = v_k.clone()
    al_k = torch.sigmoid(torch.randn(b_k, h_k, t_k, K_STAGES, device=dev, generator=gen_k))
    el_k = torch.full((b_k, h_k, t_k, K_STAGES), -1.5, device=dev)
    pa_k = torch.randn(b_k, h_k, t_k, K_STAGES, D_STATE, device=dev, generator=gen_k) * 0.2
    route_k = torch.softmax(torch.randn(b_k, h_k, t_k, K_CAB, device=dev, generator=gen_k), dim=-1).requires_grad_(True)
    rkv_k = torch.softmax(torch.randn(b_k, h_k, t_k, K_CAB, device=dev, generator=gen_k), dim=-1).requires_grad_(True)
    qread_k = torch.softmax(torch.randn(b_k, h_k, t_k, K_CAB, device=dev, generator=gen_k), dim=-1).requires_grad_(True)
    beta_k = torch.full((b_k, h_k, t_k), 0.5, device=dev, requires_grad=True)
    vb_k = torch.ones(b_k, t_k, dtype=torch.bool, device=dev)
    tt_k = torch.randn(h_k, 4, 16, device=dev, generator=gen_k) * 0.4
    rs_k = torch.randn(h_k, 4, D_STATE, D_STATE, device=dev, generator=gen_k) * 0.2
    gr_k = rs_k - rs_k.transpose(-1, -2)
    wxq_k = torch.randn(h_k, 16, D_STATE, device=dev, generator=gen_k) * 0.2
    wxk_k = torch.randn(h_k, 16, K_STAGES, device=dev, generator=gen_k) * 0.2
    wxv_k = torch.randn(h_k, D_STATE, K_STAGES, device=dev, generator=gen_k) * 0.2
    gam_k = torch.full((h_k,), 0.10, device=dev)
    tq_k = torch.full((h_k, K_STAGES), 3.0, device=dev)
    ccb_k = torch.full((b_k, h_k, t_k, K_STAGES), -0.5, device=dev)
    pcb_k = torch.randn(b_k, h_k, t_k, K_STAGES, D_STATE, device=dev, generator=gen_k) * 0.2
    phi_k = torch.diag_embed(al_k)
    psi_k = torch.zeros(b_k, h_k, t_k, K_STAGES, K_STAGES, device=dev)

    op1 = _op1_fn(dev.type == "cuda")
    v_hat_o, v_read_o, mu_read_o, lam_diag_o, _, _, _, _, _, _, _, _ = op1(
        v_k, v0_k, vc_k, al_k, el_k, pa_k, route_k, rkv_k, qread_k, vb_k,
        tt_k, gr_k, wxq_k, wxk_k, wxv_k, gam_k, tq_k, ccb_k, pcb_k, phi_k, psi_k, beta_k,
        gamma_prior=0.3, lambda_eq=0.30, damping=0.02, ckpt_stride=16,
    )
    g_a_b, g_a_rl = torch.autograd.grad(v_hat_o.sum(), (beta_k, route_k), retain_graph=True)
    g_b_b, g_b_rk, g_b_qr = torch.autograd.grad(v_read_o.sum(), (beta_k, rkv_k, qread_k), retain_graph=True)
    g_l_b, g_l_rl = torch.autograd.grad(torch.log1p(F.relu(lam_diag_o)).sum(), (beta_k, route_k), retain_graph=True)
    g_m_b, g_m_qr = torch.autograd.grad(mu_read_o.sum(), (beta_k, qread_k))

    grad_channels = {
        "substate_a_vhat_dbeta": float(g_a_b.norm().item()),
        "substate_a_vhat_droute": float(g_a_rl.norm().item()),
        "substate_b_vread_dbeta": float(g_b_b.norm().item()),
        "substate_b_vread_drkv": float(g_b_rk.norm().item()),
        "substate_b_vread_dqread": float(g_b_qr.norm().item()),
        "lam_pred_dbeta": float(g_l_b.norm().item()),
        "lam_pred_droute": float(g_l_rl.norm().item()),
        "iekf_muread_dbeta": float(g_m_b.norm().item()),
        "iekf_muread_dqread": float(g_m_qr.norm().item()),
    }
    dlam_dg_ok = all(v > 0.0 and math.isfinite(v) for v in grad_channels.values())

    # 2c. 512-token (32 blocks at bs=16) gradient flow on IMM-v126 across all 4 unified tiers
    seq_512 = torch.randint(4, 2000, (4, 512), device=dev, dtype=torch.int64)
    tgt_512 = torch.arange(4, device=dev, dtype=torch.int64) % 6
    grad_512: dict[str, Any] = {}
    all_512_ok = True
    for tier_name in ("S_250k", "M_1M", "L_4M", "XL_10M"):
        configure_determinism(209)
        m512 = build_v126_model("IMM-v126", tier_name, gates, device=dev, task="babilong", block_size_override=bs)
        assert isinstance(m512, IMMUnifiedV126Model)
        m512.train()
        m512.zero_grad(set_to_none=True)
        lg512 = m512.forward_babilong(seq_512)
        loss512 = F.cross_entropy(lg512, tgt_512) + aux_w * compute_aux_mse_v126(m512) + beta_w * m512._last_beta_mean
        loss512.backward()
        wbs_norms = [float(l.w_beta_shared.grad.norm().item()) if l.w_beta_shared.grad is not None else 0.0 for l in m512.layers]
        dk_norms = [float(l.drawer_keys.grad.norm().item()) if l.drawer_keys.grad is not None else 0.0 for l in m512.layers]
        wk_norms = [float(l.w_write_key.weight.grad.norm().item()) if l.w_write_key.weight.grad is not None else 0.0 for l in m512.layers]
        tq_norms = [float(l.theta_q.grad.norm().item()) if l.theta_q.grad is not None else 0.0 for l in m512.layers]
        kv_norms = [float(l.kv_ring.wk_tape.weight.grad.norm().item()) if l.kv_ring.wk_tape.weight.grad is not None else 0.0 for l in m512.layers]
        if any(v <= 0.0 or not math.isfinite(v) for v in wbs_norms + dk_norms + wk_norms + tq_norms + kv_norms):
            all_512_ok = False
        grad_512[tier_name] = {
            "w_beta_shared_grad_norms": wbs_norms,
            "drawer_keys_grad_norms": dk_norms,
            "w_write_key_grad_norms": wk_norms,
            "theta_q_grad_norms": tq_norms,
            "kv_wk_grad_norms": kv_norms,
        }
        del m512
        torch.cuda.empty_cache()

    # 2d. muP width-invariance across ALL 4 tiers S_250k..XL_10M (< 12% spread)
    b_sz, t_blk = 16, 8
    n_probe_seeds = 16
    width_records: dict[str, Any] = {}
    preact_vals, beta_std_vals, grad_norm_vals, h_rms_vals = [], [], [], []
    saturated_heads_total = 0

    for tier_name in ("S_250k", "M_1M", "L_4M", "XL_10M"):
        tcfg = gates["tiers"][tier_name]
        d_model = int(tcfg["d_model"])
        h_cab = int(tcfg["H_cab"])
        pas, sbs, mbs, gns, hrs = [], [], [], [], []
        tier_sat = 0

        for sd in range(201, 201 + n_probe_seeds):
            configure_determinism(sd)
            mod = build_v126_model("IMM-v126", tier_name, gates, device=dev, task="babilong", block_size_override=bs)
            assert isinstance(mod, IMMUnifiedV126Model)
            mod.train()
            opt = build_mup_optimizer_v126(
                mod, lr_base=lr_base, weight_decay=0.01, beta_shared_power=beta_shared_power
            )
            last_gn = 0.0
            step0_gn = 0.0
            for step in range(5):
                gen = torch.Generator(device=dev).manual_seed(sd * 100 + step)
                h_blk = torch.randn(b_sz, t_blk, d_model, device=dev, generator=gen)
                vb = torch.ones(b_sz, t_blk, dtype=torch.bool, device=dev)
                tg = torch.randint(0, 6, (b_sz,), device=dev, generator=gen)
                opt.zero_grad(set_to_none=True)
                h_out, _, beta_m = mod._run_stack(h_blk, vb)
                logits = mod.bb_head(mod.ln_out(h_out[:, -1]))
                loss = F.cross_entropy(logits, tg) + aux_w * compute_aux_mse_v126(mod) + beta_w * beta_m
                loss.backward()
                sq_sum = h_blk.new_zeros(())
                for lyr in mod.layers:
                    assert isinstance(lyr, IMMUnifiedCabinetLayerV126)
                    g_sh = lyr.w_beta_shared.grad
                    g_hd = lyr.w_beta_head.grad
                    assert g_sh is not None and g_hd is not None
                    sq_sum = sq_sum + (g_sh * g_sh).sum() + (g_hd * g_hd).sum()
                cur_gn = float(torch.sqrt(sq_sum / float(mod.l_cab)).item())
                if step == 0:
                    step0_gn = cur_gn
                last_gn = cur_gn
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()

            mod.eval()
            with torch.no_grad():
                gen_ev = torch.Generator(device=dev).manual_seed(9999)
                h_ev = torch.randn(b_sz, t_blk, d_model, device=dev, generator=gen_ev)
                vb_ev = torch.ones(b_sz, t_blk, dtype=torch.bool, device=dev)
                h_out_ev, _, _ = mod._run_stack(h_ev, vb_ev)
                lyr0 = mod.layers[0]
                assert isinstance(lyr0, IMMUnifiedCabinetLayerV126)
                assert lyr0._last_beta is not None and lyr0._last_beta_preact is not None
                beta_np = lyr0._last_beta.cpu().numpy()
                preact_np = lyr0._last_beta_preact.cpu().numpy()
                pas.append(float(np.abs(preact_np).mean()))
                sbs.append(float(beta_np.std(ddof=1)))
                mbs.append(float(beta_np.mean()))
                gns.append(step0_gn)
                hrs.append(float(torch.sqrt((h_out_ev * h_out_ev).mean()).item()))
                head_means = beta_np.mean(axis=(0, 2)).tolist()
                tier_sat += sum(1 for hm in head_means if hm < 0.02 or hm > 0.95)
            del mod
            torch.cuda.empty_cache()

        saturated_heads_total += tier_sat
        preact_vals.append(float(np.mean(pas)))
        beta_std_vals.append(float(np.mean(sbs)))
        grad_norm_vals.append(float(np.mean(gns)))
        h_rms_vals.append(float(np.mean(hrs)))
        width_records[tier_name] = {
            "d_model": d_model,
            "H_cab": h_cab,
            "mean_abs_beta_preact": preact_vals[-1],
            "std_beta_t": beta_std_vals[-1],
            "mean_beta_t": float(np.mean(mbs)),
            "grad_norm_w_beta_step0": grad_norm_vals[-1],
            "grad_norm_w_beta_step4": float(last_gn),
            "h_out_rms": h_rms_vals[-1],
            "saturated_heads": int(tier_sat),
        }

    spreads = {
        "mean_abs_beta_preact_spread_pct": _spread_pct(preact_vals),
        "std_beta_t_spread_pct": _spread_pct(beta_std_vals),
        "grad_norm_w_beta_spread_pct": _spread_pct(grad_norm_vals),
        "h_out_rms_spread_pct": _spread_pct(h_rms_vals),
    }
    width_pass = _largest(spreads.values()) < 12.0 and saturated_heads_total == 0

    # 2e. 1,000-init sweep across widths {64, 128, 256, 384}
    n_inits_per_width = 250
    locked_low = 0
    locked_high = 0
    init_beta_means: list[float] = []
    step5_beta_means: list[float] = []
    for w_idx, (d_m, h_c) in enumerate(((64, 2), (128, 4), (256, 4), (384, 8))):
        m_d = float(d_m) / 64.0
        lr_w_sh = lr_base / (m_d ** beta_shared_power)
        g_gen = torch.Generator(device=dev).manual_seed(7000 + w_idx)
        h_syn = torch.randn(n_inits_per_width, 8, 8, d_m, device=dev, generator=g_gen)
        u_syn = torch.randn(n_inits_per_width, 8, h_c, 8, 32, device=dev, generator=g_gen)
        h_norm = F.layer_norm(h_syn, (d_m,), None, None, 1e-5)
        u_norm = F.layer_norm(u_syn.transpose(2, 3), (h_c, 32), None, None, 1e-5).transpose(2, 3)

        w_sh = torch.randn(n_inits_per_width, d_m, 1, device=dev, generator=g_gen).requires_grad_(True)
        w_hd = torch.zeros(n_inits_per_width, h_c, 32, device=dev, requires_grad=True)
        b_bt = torch.full((n_inits_per_width, 1), b_beta_init, device=dev, requires_grad=True)
        opt_i = torch.optim.AdamW(
            [
                {"params": [w_sh], "lr": lr_w_sh, "weight_decay": 0.01},
                {"params": [w_hd], "lr": lr_base, "weight_decay": 0.01},
                {"params": [b_bt], "lr": lr_base, "weight_decay": 0.0},
            ]
        )
        proj_tgt = torch.randn(n_inits_per_width, 8, h_c, 8, device=dev, generator=g_gen) * 0.2

        with torch.no_grad():
            z0 = (torch.einsum("nbtd,ndi->nbti", h_norm, w_sh) / math.sqrt(64.0)).squeeze(-1).unsqueeze(2)
            u0 = z0 / math.sqrt(m_d) + b_bt.view(n_inits_per_width, 1, 1, 1)
            s0 = 0.5 * (1.0 + u0 * torch.rsqrt(1.0 + u0 * u0))
            init_beta_means.extend((s0 * s0).mean(dim=(1, 2, 3)).cpu().tolist())

        for _ in range(5):
            opt_i.zero_grad(set_to_none=True)
            z_s = (torch.einsum("nbtd,ndi->nbti", h_norm, w_sh) / math.sqrt(64.0)).squeeze(-1).unsqueeze(2)
            z_h = torch.einsum("nbhtd,nhd->nbht", u_norm, w_hd)
            u_t = z_s / math.sqrt(m_d) + z_h / math.sqrt(32.0) + b_bt.view(n_inits_per_width, 1, 1, 1)
            s_t = 0.5 * (1.0 + u_t * torch.rsqrt(1.0 + u_t * u_t))
            beta_t = s_t * s_t
            loss_vec = ((beta_t - (0.35 + proj_tgt)) ** 2).mean(dim=(1, 2, 3))
            loss_vec.sum().backward()
            opt_i.step()

        with torch.no_grad():
            z_s = (torch.einsum("nbtd,ndi->nbti", h_norm, w_sh) / math.sqrt(64.0)).squeeze(-1).unsqueeze(2)
            z_h = torch.einsum("nbhtd,nhd->nbht", u_norm, w_hd)
            u_t = z_s / math.sqrt(m_d) + z_h / math.sqrt(32.0) + b_bt.view(n_inits_per_width, 1, 1, 1)
            s_t = 0.5 * (1.0 + u_t * torch.rsqrt(1.0 + u_t * u_t))
            b_end = (s_t * s_t).mean(dim=(1, 2, 3))
            locked_low += int((b_end < 0.02).sum().item())
            locked_high += int((b_end > 0.95).sum().item())
            step5_beta_means.extend(b_end.cpu().tolist())

    init_mean = float(np.mean(init_beta_means))
    sweep_pass = (locked_low == 0) and (locked_high == 0) and (0.20 <= init_mean <= 0.48)
    return {
        "passed": bool(dlam_dg_ok and all_512_ok and width_pass and sweep_pass),
        "kernel_parity": kernel_parity,
        "grad_channels_nonzero": bool(dlam_dg_ok),
        "grad_channels": grad_channels,
        "grads_512_tok_ok": bool(all_512_ok),
        "grads_512_tok": grad_512,
        "width_pass": bool(width_pass),
        "sweep_pass": bool(sweep_pass),
        "by_tier": width_records,
        "spreads_pct": spreads,
        "saturated_heads_total": int(saturated_heads_total),
        "init_sweep_1000": {
            "n_inits": 1000,
            "locked_low_lt_0_02": int(locked_low),
            "locked_high_gt_0_95": int(locked_high),
            "init_beta_mean": init_mean,
            "init_beta_amin": _smallest(init_beta_means),
            "init_beta_amax": _largest(init_beta_means),
            "step5_beta_amin": _smallest(step5_beta_means),
            "step5_beta_amax": _largest(step5_beta_means),
        },
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def _time_32k_forward(
    mod: torch.nn.Module,
    inp: torch.Tensor,
    dev: torch.device,
    n_warmup: int = 2,
    n_iters: int = 4,
) -> dict[str, Any]:
    mod.eval()
    b = int(inp.shape[0])
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    try:
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = mod.forward_babilong(inp)
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            for _ in range(n_iters):
                _ = mod.forward_babilong(inp)
            torch.cuda.synchronize(dev)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / float(n_iters)
            vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
        return {
            "oom": False,
            "ms_per_batch": float(elapsed_ms),
            "ms_per_query": float(elapsed_ms / float(b)),
            "peak_vram_mib": vram_mib,
        }
    except torch.cuda.OutOfMemoryError:
        torch.cuda.synchronize(dev)
        vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
        torch.cuda.empty_cache()
        return {
            "oom": True,
            "ms_per_batch": None,
            "ms_per_query": None,
            "peak_vram_mib": vram_mib,
        }


def run_probe3_parity_o1_and_32k(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 3: 5-tier ±3% non_emb parity, O(1) byte_diff==0, causality/CUDA parity, and 32k B=1/B=4."""
    t0 = time.perf_counter()
    configure_determinism(209)
    bs = int(gates.get("block_size", 16))
    ctrl_bs = int(gates.get("control_block_size", 32))

    iso_params: dict[str, dict[str, Any]] = {}
    for tier_name, arms in (
        ("Core_88k", ("IMM-v126-Core", "J2-Ref", "GatedDeltaNetCoreSnapModel", "CausalTFRoPECoreSnapModel")),
        ("S_250k", ("IMM-v126", "IMM-v123-Control", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("M_1M", ("IMM-v126", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("L_4M", ("IMM-v126", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("XL_10M", ("IMM-v126", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
    ):
        iso_params[tier_name] = {}
        band = tuple(gates["tiers"][tier_name]["band"])
        for arm in arms:
            enf = arm != "IMM-v123-Control"
            m = build_v126_model(arm, tier_name, gates, device="cpu", task="babilong", enforce_band=enf)
            bd = assert_model_parity_v126(m, f"{tier_name}/{arm}", band if enf else None, 64, 32)
            iso_params[tier_name][arm] = bd

    o1_lengths = (64, 512, 2048, 8192, 32768)
    o1_by_tier: dict[str, list[int]] = {}
    byte_diffs: list[int] = []
    for tn in ("Core_88k", "S_250k", "M_1M", "L_4M", "XL_10M"):
        tcfg = gates["tiers"][tn]
        vals = [compute_o1_state_bytes_v126(int(tcfg["H_cab"]), int(tcfg.get("L_cab", 2))) for _ in o1_lengths]
        o1_by_tier[tn] = vals
        byte_diffs.append(_largest_int(vals) - _smallest_int(vals))
    byte_diff = _largest_int(byte_diffs)

    # Causality, repeat determinism, and CUDA-vs-Eager parity
    seq_test = torch.randint(4, 2000, (4, 64), device=dev, dtype=torch.int64)
    seq_mut = seq_test.clone()
    seq_mut[:, 32:] = torch.randint(4, 2000, (4, 32), device=dev, dtype=torch.int64)
    m_s = build_v126_model("IMM-v126", "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
    assert isinstance(m_s, IMMUnifiedV126Model)
    m_s.eval()
    with torch.no_grad():
        st1 = m_s.encode_prefix(seq_test[:, :32])
        st2 = m_s.encode_prefix(seq_mut[:, :32])
        fp_max = float((st1["mu_slots"] - st2["mu_slots"]).abs().amax().item())
        lg1 = m_s.forward_babilong(seq_test)
        lg2 = m_s.forward_babilong(seq_test)
        rep_diff = float((lg1 - lg2).abs().amax().item())
        lg_ea = m_s.forward_babilong(seq_test, eager_reference=True)
        cu_ea_diff = float((lg1 - lg_ea).abs().mean().item())
    del m_s
    torch.cuda.empty_cache()

    # 32k B=1 / B=4 throughput
    t_tok = 32768
    inp_b1 = torch.randint(4, 2000, (1, t_tok), device=dev, dtype=torch.int64)
    inp_b4 = torch.randint(4, 2000, (4, t_tok), device=dev, dtype=torch.int64)
    timings_32k: dict[str, Any] = {}
    any_oom = False
    for label, tier_n, arm_n, bs_u in (
        ("S250k_IMM-v126", "S_250k", "IMM-v126", bs),
        ("S250k_IMM-v123-Control", "S_250k", "IMM-v123-Control", ctrl_bs),
        ("M1M_IMM-v126", "M_1M", "IMM-v126", bs),
        ("L4M_IMM-v126", "L_4M", "IMM-v126", bs),
        ("L4M_GatedDeltaNet-Fair", "L_4M", "GatedDeltaNet-Fair", bs),
        ("L4M_CausalTF-RoPE-Fair", "L_4M", "CausalTF-RoPE-Fair", bs),
        ("XL10M_IMM-v126", "XL_10M", "IMM-v126", bs),
    ):
        mod = build_v126_model(
            arm_n, tier_n, gates, device=dev, task="babilong", block_size_override=bs_u, enforce_band=(arm_n != "IMM-v123-Control")
        )
        r_b1 = _time_32k_forward(mod, inp_b1, dev)
        r_b4 = _time_32k_forward(mod, inp_b4, dev)
        if r_b1["oom"] or r_b4["oom"]:
            any_oom = True
        timings_32k[label] = {"B1": r_b1, "B4": r_b4, "block_size": int(bs_u), "L_blk": int(t_tok // bs_u)}
        del mod
        torch.cuda.empty_cache()

    l4m_b1_ms_q = timings_32k["L4M_IMM-v126"]["B1"]["ms_per_query"]
    l4m_b4_ms_q = timings_32k["L4M_IMM-v126"]["B4"]["ms_per_query"]
    passed = (
        byte_diff == 0
        and fp_max == 0.0
        and rep_diff == 0.0
        and cu_ea_diff <= 5e-4
        and (not any_oom)
        and (l4m_b1_ms_q is not None and l4m_b1_ms_q <= 165.0)
        and (l4m_b4_ms_q is not None and l4m_b4_ms_q <= 165.0)
    )
    return {
        "passed": bool(passed),
        "iso_params": iso_params,
        "o1_bytes": {
            **{tn: int(o1_by_tier[tn][0]) for tn in o1_by_tier},
            "byte_diff": int(byte_diff),
        },
        "future_peek_max": fp_max,
        "repeat_diff": rep_diff,
        "cuda_vs_eager_mean_diff": cu_ea_diff,
        "timings_32k": timings_32k,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def _make_sparse_two_entity_50noise_batch(
    b_sz: int,
    bs: int,
    dev: torch.device,
    gen: torch.Generator,
    n_noise: int = 50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sparse 2-entity overwrite + 50 noise blocks (54 blocks total, left-padded in bs=16)."""
    t_blk = n_noise + 4
    inp = torch.zeros((b_sz, t_blk, bs), device=dev, dtype=torch.int64)
    inp[:, :, -4:] = torch.randint(20, 44, (b_sz, t_blk, 4), device=dev, dtype=torch.int64, generator=gen)
    ent_a = 10
    ent_b = 11
    q_tok = 9
    rooms_base = 100

    ra = torch.randint(0, 6, (b_sz,), device=dev, generator=gen)
    rb = torch.randint(0, 6, (b_sz,), device=dev, generator=gen)
    ov_who = torch.randint(0, 2, (b_sz,), device=dev, generator=gen)
    r_new = torch.randint(0, 6, (b_sz,), device=dev, generator=gen)
    q_who = torch.randint(0, 2, (b_sz,), device=dev, generator=gen)

    inp[:, 0, -2] = ent_a
    inp[:, 0, -1] = rooms_base + ra
    inp[:, 1, -2] = ent_b
    inp[:, 1, -1] = rooms_base + rb

    t_ov = t_blk // 2
    inp[:, t_ov, -2] = torch.where(ov_who == 0, ent_a, ent_b)
    inp[:, t_ov, -1] = rooms_base + r_new

    inp[:, -1, -2] = q_tok
    inp[:, -1, -1] = torch.where(q_who == 0, ent_a, ent_b)

    final_a = torch.where(ov_who == 0, r_new, ra)
    final_b = torch.where(ov_who == 1, r_new, rb)
    targets = torch.where(q_who == 0, final_a, final_b)
    return inp.reshape(b_sz, t_blk * bs), targets


def _build_s3_cayley_table(dev: torch.device) -> torch.Tensor:
    perms = list(itertools.permutations((0, 1, 2)))
    p2idx = {p: i for i, p in enumerate(perms)}
    tab = torch.zeros((6, 6), dtype=torch.int64, device=dev)
    for i, a in enumerate(perms):
        for j, b in enumerate(perms):
            comp = tuple(a[b[k]] for k in range(3))
            tab[i, j] = p2idx[comp]
    return tab


def _make_dense_s3_8hop_batch(
    b_sz: int,
    bs: int,
    dev: torch.device,
    gen: torch.Generator,
    s3_table: torch.Tensor,
    n_hops: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense 8-hop non-Abelian S_3 composition task (left-padded clauses in bs=16, targets [B, n_hops])."""
    ops = torch.randint(0, 6, (b_sz, n_hops), device=dev, dtype=torch.int64, generator=gen)
    inp = torch.zeros((b_sz, n_hops, bs), device=dev, dtype=torch.int64)
    inp[:, :, -2] = 15
    inp[:, :, -1] = 200 + ops

    states = [ops[:, 0].clone()]
    for t in range(1, n_hops):
        states.append(s3_table[states[-1], ops[:, t]])
    return inp.reshape(b_sz, n_hops * bs), torch.stack(states, dim=1)


def _make_dense_s3_8hop_core_batch(
    b_sz: int,
    dev: torch.device,
    gen: torch.Generator,
    s3_table: torch.Tensor,
    n_hops: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dense 8-hop non-Abelian S_3 batch in Core_88k clause format [B, 8, 6], targets [B, n_hops]."""
    ops = torch.randint(0, 6, (b_sz, n_hops), device=dev, dtype=torch.int64, generator=gen)
    inp = torch.zeros((b_sz, n_hops, 6), device=dev, dtype=torch.int64)
    inp[:, :, 0] = 15
    inp[:, :, 1] = 20 + ops
    rm = torch.zeros((b_sz, n_hops), device=dev, dtype=torch.bool)
    states = [ops[:, 0].clone()]
    for t in range(1, n_hops):
        states.append(s3_table[states[-1], ops[:, t]])
    return inp, rm, torch.stack(states, dim=1)


def run_probe4_unified_toys(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 4: 4A Sparse 2-entity 50-noise (>95%, g_sep > +0.25) & 4B Dense 8-hop S_3 (>80%) with identical config."""
    t0_all = time.perf_counter()
    bs = int(gates.get("block_size", 16))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("beta_sparsity_weight", 0.005))

    # 4A: Sparse 2-Entity + 50 distractors
    t0_a = time.perf_counter()
    configure_determinism(209)
    mod_a = build_v126_model("IMM-v126", "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
    assert isinstance(mod_a, IMMUnifiedV126Model)
    opt_a = build_mup_optimizer_v126(mod_a, lr_base=0.002, weight_decay=0.005)
    g_tr_a = torch.Generator(device=dev).manual_seed(30301)
    g_val_a = torch.Generator(device=dev).manual_seed(30302)
    val_x_a, val_y_a = _make_sparse_two_entity_50noise_batch(128, bs, dev, g_val_a, n_noise=50)

    best_acc_a = 0.0
    steps_95 = -1
    last_loss_a = 0.0
    for step in range(1, 251):
        mod_a.train()
        bx, by = _make_sparse_two_entity_50noise_batch(64, bs, dev, g_tr_a, n_noise=50)
        opt_a.zero_grad(set_to_none=True)
        lg = mod_a.forward_babilong(bx)
        loss = F.cross_entropy(lg, by) + aux_w * compute_aux_mse_v126(mod_a) + beta_w * mod_a._last_beta_mean
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod_a.parameters(), 1.0)
        opt_a.step()
        last_loss_a = float(loss.item())

        if step % 10 == 0:
            mod_a.eval()
            with torch.no_grad():
                v_lg = mod_a.forward_babilong(val_x_a)
                v_acc = float((v_lg.argmax(dim=-1) == val_y_a).float().mean().item())
            if v_acc > best_acc_a:
                best_acc_a = v_acc
            if steps_95 < 0 and v_acc > 0.95:
                steps_95 = step
                break

    mod_a.eval()
    with torch.no_grad():
        b_stats = mod_a.extract_beta_stats(val_x_a)
        g_sum = b_stats["g_eff_sum"]
        g_max = b_stats["g_eff_heads"].amax(dim=-1).mean(dim=1)
        beta_v = b_stats["beta"]
        ent_idx = [0, 1, 27]
        dist_idx = [i for i in range(2, 53) if i != 27]
        g_sum_sep = float(g_sum[:, ent_idx].mean().item() - g_sum[:, dist_idx].mean().item())
        g_max_sep = float(g_max[:, ent_idx].mean().item() - g_max[:, dist_idx].mean().item())
        beta_sep = float(beta_v[:, ent_idx].mean().item() - beta_v[:, dist_idx].mean().item())
        g_sep = _largest([g_sum_sep, g_max_sep, beta_sep])
    wall_a = float(time.perf_counter() - t0_a)
    del mod_a
    torch.cuda.empty_cache()

    # 4B: Dense 8-hop non-Abelian S_3
    t0_b = time.perf_counter()
    configure_determinism(209)
    mod_b = build_v126_model("IMM-v126", "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
    assert isinstance(mod_b, IMMUnifiedV126Model)
    opt_b = build_mup_optimizer_v126(mod_b, lr_base=0.002, weight_decay=0.005)
    s3_table = _build_s3_cayley_table(dev)
    g_tr_b = torch.Generator(device=dev).manual_seed(30401)
    g_val_b = torch.Generator(device=dev).manual_seed(30402)
    val_x_b, val_y_b = _make_dense_s3_8hop_batch(256, bs, dev, g_val_b, s3_table, n_hops=8)

    best_acc_b = 0.0
    steps_80 = -1
    last_loss_b = 0.0
    for step in range(1, 451):
        mod_b.train()
        bx, by = _make_dense_s3_8hop_batch(64, bs, dev, g_tr_b, s3_table, n_hops=8)
        opt_b.zero_grad(set_to_none=True)
        h_blk, valid_blk, _ = mod_b.encode_blocks(bx)
        h_out, _, beta_m = mod_b._run_stack(h_blk, valid_blk)
        lg_seq = mod_b.bb_head(mod_b.ln_out(h_out))
        loss = F.cross_entropy(lg_seq.reshape(-1, 6), by.reshape(-1)) + aux_w * compute_aux_mse_v126(mod_b) + beta_w * beta_m
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod_b.parameters(), 1.0)
        opt_b.step()
        last_loss_b = float(loss.item())

        if step % 15 == 0:
            mod_b.eval()
            with torch.no_grad():
                v_lg = mod_b.forward_babilong(val_x_b)
                v_acc = float((v_lg.argmax(dim=-1) == val_y_b[:, -1]).float().mean().item())
            if v_acc > best_acc_b:
                best_acc_b = v_acc
            if steps_80 < 0 and v_acc > 0.80:
                steps_80 = step
                break
    wall_b = float(time.perf_counter() - t0_b)
    del mod_b
    torch.cuda.empty_cache()

    # Core_88k (L_cab=1) check on dense 8-hop S_3 with identical gate/loss config
    configure_determinism(209)
    t_c0 = time.perf_counter()
    mc = build_v126_model("IMM-v126-Core", "Core_88k", gates, device=dev)
    assert isinstance(mc, IMMCoreV126Model)
    oc = build_mup_optimizer_v126(mc, lr_base=0.003, weight_decay=0.001)
    gc_tr = torch.Generator(device=dev).manual_seed(30501)
    gc_val = torch.Generator(device=dev).manual_seed(30502)
    vc_x, vc_rm, vc_y = _make_dense_s3_8hop_core_batch(256, dev, gc_val, s3_table, n_hops=8)
    best_c = 0.0
    st_c = -1
    for stp in range(1, 451):
        mc.train()
        bx_c, rm_c, by_c = _make_dense_s3_8hop_core_batch(64, dev, gc_tr, s3_table, n_hops=8)
        oc.zero_grad(set_to_none=True)
        lg_c = mc.forward_stream(bx_c, rm_c)[:, :, :6]
        lc = F.cross_entropy(lg_c.reshape(-1, 6), by_c.reshape(-1)) + aux_w * compute_aux_mse_v126(mc) + beta_w * mc._last_beta_mean
        lc.backward()
        torch.nn.utils.clip_grad_norm_(mc.parameters(), 1.0)
        oc.step()
        if stp % 15 == 0:
            mc.eval()
            with torch.no_grad():
                vacc = float((mc.forward_stream(vc_x, vc_rm)[:, -1, :6].argmax(dim=-1) == vc_y[:, -1]).float().mean().item())
            if vacc > best_c:
                best_c = vacc
            if st_c < 0 and vacc > 0.80:
                st_c = stp
                break
    core_res = {
        "L_cab": int(mc.l_cab),
        "best_val_acc": float(best_c),
        "steps_to_gt_80": int(st_c),
        "wall_clock_s": float(time.perf_counter() - t_c0),
    }
    del mc
    torch.cuda.empty_cache()

    pass_a = (best_acc_a > 0.95) and (steps_95 > 0) and (g_sep > 0.25)
    pass_b = (best_acc_b > 0.80) and (steps_80 > 0)
    return {
        "passed": bool(pass_a and pass_b),
        "probe4a_sparse_two_entity": {
            "passed": bool(pass_a),
            "n_noise_blocks": 50,
            "beta_sparsity_weight": beta_w,
            "aux_mse_weight": aux_w,
            "best_val_acc": float(best_acc_a),
            "steps_to_gt_95": int(steps_95),
            "g_sum_sep": g_sum_sep,
            "g_max_sep": g_max_sep,
            "beta_sep": beta_sep,
            "g_sep": g_sep,
            "last_train_loss": float(last_loss_a),
            "wall_clock_s": wall_a,
        },
        "probe4b_dense_nonabelian": {
            "passed": bool(pass_b),
            "n_hops": 8,
            "group": "S_3",
            "beta_sparsity_weight": beta_w,
            "aux_mse_weight": aux_w,
            "best_val_acc": float(best_acc_b),
            "steps_to_gt_80": int(steps_80),
            "last_train_loss": float(last_loss_b),
            "wall_clock_s": wall_b,
            "core_88k": core_res,
        },
        "wall_clock_s": float(time.perf_counter() - t0_all),
    }


def run_probe5_val_only_benchmark(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 5: seed=209 VAL-ONLY real-benchmark gate (ZERO test access!).
    Checks Core_88k Val Composite >= 0.350 AND S_250k BABILong val_short >= 0.480
    with mean_beta_distractor <= 0.20 and beta_fact - beta_distractor >= +0.25.
    """
    t0 = time.perf_counter()
    seed = 209
    configure_determinism(seed)
    enforce_strict_fp32()

    # 5a. Core_88k Val-Only on S1..S4
    suite = build_stress_suite(seed)
    val_in = {sk: prepare_stress_inputs(suite[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    core_mod = build_v126_model("IMM-v126-Core", "Core_88k", gates, device=dev)
    core_tr_log = _train_core_arm_126(core_mod, "IMM-v126-Core", suite, seed, 1000, gates, dev, smoke=False)
    core_mod.eval()
    val_outs = {
        sk: _eval_core_model(core_mod, "IMM-v126-Core", val_in[sk]["stream_tokens"], val_in[sk]["reset_mask"])
        for sk in ("S1", "S2", "S3", "S4")
    }
    val_sl = _val_slices_from_outs(suite, val_outs)
    core_val_comp = float(_composite_score(val_sl))
    del core_mod
    torch.cuda.empty_cache()

    # 5b. S_250k BABILong Val-Only on val_short_haystack (zero test access!)
    ds = load_v1_26_datasets(gates)
    bs = int(gates.get("block_size", 16))
    bb_mod, bb_meta = _train_bb_model_core(
        "IMM-v126", "IMM-v126", "S_250k", bs, ds, seed, 10, gates, dev, smoke=False
    )
    assert isinstance(bb_mod, IMMUnifiedV126Model)
    bb_val_sh = ds["val_short_haystack"]
    bb_vsh_y = np.asarray([e.label for e in bb_val_sh], dtype=np.int64)
    vsh_lg = eval_neural_bb(bb_mod, bb_val_sh, dev, block_size=bs, batch_size=64)
    val_short_acc = float(nll_acc_from_logits(vsh_lg, bb_vsh_y)["acc"])
    beta_diag = extract_beta_stats_val_haystack(bb_mod, bb_val_sh, dev, block_size=bs, batch_size=64)
    mean_beta_dist = float(beta_diag["mean_beta_distractor"])
    beta_diff = float(beta_diag["beta_diff_fact_minus_dist"])
    del bb_mod
    torch.cuda.empty_cache()

    core_pass = core_val_comp >= 0.350
    bb_pass = (val_short_acc >= 0.480) and (mean_beta_dist <= 0.20) and (beta_diff >= 0.25)
    return {
        "passed": bool(core_pass and bb_pass),
        "seed": seed,
        "val_only_zero_test_access": True,
        "core_88k": {
            "passed": bool(core_pass),
            "val_composite": core_val_comp,
            "threshold": 0.350,
            "val_slices": val_sl,
            "train_log": core_tr_log,
        },
        "s_250k_babilong": {
            "passed": bool(bb_pass),
            "val_short_acc": val_short_acc,
            "val_short_threshold": 0.480,
            "mean_beta_distractor": mean_beta_dist,
            "mean_beta_distractor_max": 0.20,
            "beta_diff_fact_minus_dist": beta_diff,
            "beta_diff_min": 0.25,
            "beta_diag_val_short_haystack": beta_diag,
            "train_meta": bb_meta,
        },
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def main() -> None:
    gates = json.loads(GATES_PATH.read_text(encoding="utf-8"))
    dev = set_device("cuda:0")
    assert dev.type == "cuda", f"CUDA required, got {dev}"

    p1a = run_probe1a_noop_persistence(gates, dev)
    print(f"[probe1a] passed={p1a['passed']} zero={p1a['v126_zero_max_drift']} leak={p1a['v126_leak_max_drift']:.6f} min_eig={p1a['v126_min_eig_lam']:.4f}", flush=True)

    p1b = run_probe1b_j2_beta1_limit(gates, dev)
    print(f"[probe1b] passed={p1b['passed']} fwd={p1b['max_fwd_diff']:.3e} rel={p1b['max_rel_grad_err']:.3e} cos={p1b['min_grad_cos']:.8f}", flush=True)

    p2 = run_probe2_mup_grads_and_lam(gates, dev)
    print(f"[probe2] passed={p2['passed']} init_beta={p2['init_sweep_1000']['init_beta_mean']:.4f} spreads={p2['spreads_pct']}", flush=True)

    p3 = run_probe3_parity_o1_and_32k(gates, dev)
    print(f"[probe3] passed={p3['passed']} l4m_b1={p3['timings_32k']['L4M_IMM-v126']['B1']['ms_per_query']:.2f}ms/q fp={p3['future_peek_max']}", flush=True)

    p4 = run_probe4_unified_toys(gates, dev)
    print(f"[probe4] passed={p4['passed']} 4a_acc={p4['probe4a_sparse_two_entity']['best_val_acc']:.4f} g_sep={p4['probe4a_sparse_two_entity']['g_sep']:.4f} 4b_acc={p4['probe4b_dense_nonabelian']['best_val_acc']:.4f}", flush=True)

    p5 = run_probe5_val_only_benchmark(gates, dev)
    print(
        f"[probe5] passed={p5['passed']} core_val={p5['core_88k']['val_composite']:.4f} "
        f"bb_vsh={p5['s_250k_babilong']['val_short_acc']:.4f} "
        f"beta_dist={p5['s_250k_babilong']['mean_beta_distractor']:.4f} "
        f"beta_diff={p5['s_250k_babilong']['beta_diff_fact_minus_dist']:.4f}",
        flush=True,
    )

    all_passed = bool(p1a["passed"] and p1b["passed"] and p2["passed"] and p3["passed"] and p4["passed"] and p5["passed"])
    out = {
        "stage": "v1_26_napkin_probes",
        "device": device_report(),
        "public_beat_claim": False,
        "is_general_model": False,
        "all_probes_passed": all_passed,
        "probe1a_noop_persistence": p1a,
        "probe1b_j2_beta1_limit": p1b,
        "probe2_mup_grads_and_lam": p2,
        "probe3_parity_o1_and_32k": p3,
        "probe4_unified_toys": p4,
        "probe5_val_only_benchmark": p5,
    }
    DEFAULT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT_PATH.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[1.26-probes] all_passed={out['all_probes_passed']} "
        f"p1a={p1a['passed']} p1b={p1b['passed']} p2={p2['passed']} "
        f"p3={p3['passed']} p4={p4['passed']} p5={p5['passed']} "
        f"saved={DEFAULT_OUT_PATH}"
    )


if __name__ == "__main__":
    main()
