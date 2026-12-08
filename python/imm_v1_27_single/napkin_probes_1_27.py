"""Stage 1.27 Napkin Probes 1A, 1B, 2, 3, 4A, 4B, 5 (Stage 0):
  Probe 1A: 4,096-step No-Op Persistence (a=0 drift=0.0, a=1e-5 drift <0.005, min_eig >= 0.30)
  Probe 1B: a=1.0, alpha_kv=0.0 fwd+bwd match J2 (persistent_cabinet_snap_autograd) < 1e-5
  Probe 2:  Dual-GPU parity (RTX 5070 cuda:0 & RTX 3060 cuda:1), init mean(a_t) in [0.65, 0.78],
            grad_norm(kv_wk) > 1e-4 ALL layers step 0, <12% cross-width spread 64->384, 0/1000 locked
  Probe 3:  5-Tier ±3% non_emb parity, O(1)=2080*H*L (byte_diff==0), future_peek==0.0,
            L_4M 32k B=1 <= 125 ms/q on RTX 3060 (cuda:1)
  Probe 4A: Sparse 2-Entity + 50 Distractors (>95% val acc, <20s CUDA, zero eager)
  Probe 4B: Dense 8-Hop S_3 (>80% val acc on BOTH Core_88k AND S_250k, <20s CUDA, zero eager)
  Probe 5:  seed=209 VAL-ONLY Dual-Regime Gate (ZERO test access, zero eager) + full diagnostics_1_27:
            5a Core_88k Val Composite >= 0.350 (can run on cuda:1 RTX 3060)
            5b S_250k BABILong val_short >= 0.485, mean_a_distractor <= 0.20, a_fact - a_distractor >= +0.25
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

import argparse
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
from imm_kernels.persistent_cabinet_v127_cuda import (
    persistent_cabinet_v127_autograd,
    verify_kernel_parity_v127,
)
from imm_v1_11_1_stress.stats_utils import configure_determinism, device_report, nll_acc_from_logits, set_device
from imm_v1_11_1_stress.worlds_stress import build_stress_suite, prepare_stress_inputs
from imm_v1_12_tournament.tournament import _composite_score, _val_slices_from_outs
from imm_v1_27_single.datasets_1_27 import load_v1_27_datasets
from imm_v1_27_single.diagnostics_1_27 import (
    extract_babilong_diagnostics_v127,
    extract_core_diagnostics_v127,
)
from imm_v1_27_single.micro_pools_1_27 import (
    _eval_core_model,
    _train_bb_model_core,
    _train_core_arm_127,
    compute_aux_mse_v127,
    eval_neural_bb,
)
from imm_v1_27_single.models_1_27 import (
    D_KEY,
    D_STATE,
    D_VAL,
    K_CAB,
    K_STAGES,
    IMMCoreV127Model,
    IMMUnifiedSingleKernelLayerV127,
    IMMUnifiedV127Model,
    assert_model_parity_v127,
    build_mup_optimizer_v127,
    build_v127_model,
    check_ast_zero_scaffold_v127_models,
    compute_o1_state_bytes_v127,
    enforce_strict_fp32,
)

enforce_strict_fp32()

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
PUBLIC_OUT_DIR = Path("public/data/v1_27_single_kernel")
DEFAULT_OUT_PATH = PUBLIC_OUT_DIR / "napkin_probes_1_27.json"
DEFAULT_LEDGER_PATH = PUBLIC_OUT_DIR / "stage0_revision_ledger.json"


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


def _grad_rel_err(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float]:
    diff = (ref.float() - got.float()).norm()
    rn = ref.float().norm()
    gn = got.float().norm()
    rel = float((diff / (rn + gn + 1e-12)).item())
    cos = float(F.cosine_similarity(ref.float().reshape(-1), got.float().reshape(-1), dim=0, eps=1e-12).item())
    return rel, cos


def run_probe1a_noop_persistence(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 1A: 4,096-step No-Op persistence (a=0 drift=0.0, a=1e-5 drift <0.005, min_eig >= 0.30)."""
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

        k_t = F.normalize(torch.randn(b, h, t_len, D_KEY, device=dev, generator=gen), p=2, dim=-1)
        q_t = F.normalize(torch.randn(b, h, t_len, D_KEY, device=dev, generator=gen), p=2, dim=-1)
        v_t = torch.randn(b, h, t_len, D_VAL, device=dev, generator=gen) * 0.5
        z_slot = torch.zeros(h, K_CAB, device=dev)
        w_kv = torch.full((b, h, t_len), 0.5, device=dev)
        gamma_t = torch.full((b, h, t_len), 0.25, device=dev)
        u_slot = torch.randn(b, h, t_len, D_KEY, device=dev, generator=gen) * 0.2
        km0 = torch.eye(K_CAB, D_KEY, device=dev).unsqueeze(0).expand(h, K_CAB, D_KEY).contiguous()
        vm0 = torch.zeros(h, K_CAB, D_VAL, device=dev)

        a_zero = torch.zeros(b, h, t_len, device=dev)
        a_zero[:, :, :2] = 1.0
        a_leak = torch.full((b, h, t_len), 1e-5, device=dev)
        a_leak[:, :, :2] = 1.0

        out1 = persistent_cabinet_v127_autograd(
            v_seq[:, :, :2], v0_seq[:, :, :2], erase_logit[:, :, :2], p_anc[:, :, :2],
            c_cb[:, :, :2], p_cb[:, :, :2], phi[:, :, :2], psi[:, :, :2], r_route[:, :, :2],
            a_zero[:, :, :2], k_t[:, :, :2], q_t[:, :, :2], v_t[:, :, :2], z_slot,
            w_kv[:, :, :2], gamma_t[:, :, :2], u_slot[:, :, :2], km0, vm0, valid_blk[:, :2],
            torus_theta, g_roots, wxq, wxk, wxv, gam, theta_q,
            gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
        )
        outZ = persistent_cabinet_v127_autograd(
            v_seq, v0_seq, erase_logit, p_anc, c_cb, p_cb, phi, psi, r_route,
            a_zero, k_t, q_t, v_t, z_slot, w_kv, gamma_t, u_slot, km0, vm0, valid_blk,
            torus_theta, g_roots, wxq, wxk, wxv, gam, theta_q,
            gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
        )
        outL = persistent_cabinet_v127_autograd(
            v_seq, v0_seq, erase_logit, p_anc, c_cb, p_cb, phi, psi, r_route,
            a_leak, k_t, q_t, v_t, z_slot, w_kv, gamma_t, u_slot, km0, vm0, valid_blk,
            torus_theta, g_roots, wxq, wxk, wxv, gam, theta_q,
            gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
        )

        _, _, el1, mu1, lam1, km1, vm1, _, _, _, _, _ = out1
        _, _, elZ, muZ, lamZ, kmZ, vmZ, _, _, _, _, _ = outZ
        _, _, elL, muL, lamL, kmL, vmL, _, _, _, _, _ = outL

        eye_k = torch.eye(K_STAGES, device=dev)
        exc1 = lam1 - lambda_eq * eye_k
        excZ = lamZ - lambda_eq * eye_k
        excL = lamL - lambda_eq * eye_k

        drift_el_z = float(((elZ - el1).norm() / (el1.norm() + 1e-8)).item())
        drift_mu_z = float(((muZ - mu1).norm() / (mu1.norm() + 1e-8)).item())
        drift_lam_z = float(((excZ - exc1).norm() / (exc1.norm() + 1e-8)).item())
        drift_km_z = float(((kmZ - km1).norm() / (km1.norm() + 1e-8)).item())
        drift_vm_z = float(((vmZ - vm1).norm() / (vm1.norm() + 1e-8)).item())

        drift_el_l = float(((elL - el1).norm() / (el1.norm() + 1e-8)).item())
        drift_mu_l = float(((muL - mu1).norm() / (mu1.norm() + 1e-8)).item())
        drift_lam_l = float(((excL - exc1).norm() / (exc1.norm() + 1e-8)).item())
        drift_km_l = float(((kmL - km1).norm() / (km1.norm() + 1e-8)).item())
        drift_vm_l = float(((vmL - vm1).norm() / (vm1.norm() + 1e-8)).item())

        lam_sym = 0.5 * (lamL + lamL.transpose(-1, -2))
        min_eig = float(torch.linalg.eigvalsh(lam_sym).amin().item())

    zero_max_drift = _largest([drift_el_z, drift_mu_z, drift_lam_z, drift_km_z, drift_vm_z])
    leak_max_drift = _largest([drift_el_l, drift_mu_l, drift_lam_l, drift_km_l, drift_vm_l])
    passed = (zero_max_drift == 0.0) and (leak_max_drift < 0.005) and (min_eig >= 0.30)
    return {
        "passed": bool(passed),
        "t_steps": int(t_len),
        "a0_drift": {
            "el": drift_el_z, "mu": drift_mu_z, "lam_excess": drift_lam_z,
            "K_mem": drift_km_z, "V_mem": drift_vm_z,
        },
        "a1e5_drift": {
            "el": drift_el_l, "mu": drift_mu_l, "lam_excess": drift_lam_l,
            "K_mem": drift_km_l, "V_mem": drift_vm_l,
        },
        "zero_max_drift": zero_max_drift,
        "leak_max_drift": leak_max_drift,
        "min_eig_lam": min_eig,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def run_probe1b_j2_a1_limit(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 1B: a=1.0, alpha_kv=0.0 matches v1.21 persistent_cabinet_snap_autograd < 1e-5 fwd+bwd."""
    t0 = time.perf_counter()
    configure_determinism(209)
    gamma_prior = float(gates.get("gamma_prior", 0.3))
    lambda_eq = float(gates.get("lambda_eq", 0.30))
    damping = float(gates.get("damping", 0.02))
    b, h, t_len = 2, 4, 32

    gen = torch.Generator(device=dev).manual_seed(20902)
    v_seq = (torch.randn(b, h, t_len, D_STATE, device=dev, generator=gen) * 0.35).requires_grad_(True)
    v0_seq = (torch.randn(b, h, t_len, D_STATE, device=dev, generator=gen) * 0.35).requires_grad_(True)
    alpha = torch.ones(b, h, t_len, K_STAGES, device=dev)
    erase_logit = (torch.randn(b, h, t_len, K_STAGES, device=dev, generator=gen) * 0.5 - 1.5).requires_grad_(True)
    p_anc = (torch.randn(b, h, t_len, K_STAGES, D_STATE, device=dev, generator=gen) * 0.15).requires_grad_(True)
    route_lie = torch.zeros(b, h, t_len, K_CAB, device=dev)
    route_lie[:, :, :, 0] = 1.0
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
    a_1 = torch.ones(b, h, t_len, device=dev)

    k_t = torch.randn(b, h, t_len, D_KEY, device=dev, generator=gen) * 0.4
    q_t = torch.randn(b, h, t_len, D_KEY, device=dev, generator=gen) * 0.4
    v_t = torch.randn(b, h, t_len, D_VAL, device=dev, generator=gen) * 0.3
    z_slot = torch.zeros(h, K_CAB, device=dev)
    w_kv_0 = torch.zeros(h, device=dev)
    gam_0 = torch.zeros(h, device=dev)
    u_slot = torch.zeros(h, D_KEY, device=dev)
    km0 = torch.eye(K_CAB, D_KEY, device=dev).unsqueeze(0).expand(h, K_CAB, D_KEY).contiguous()
    vm0 = torch.zeros(h, K_CAB, D_VAL, device=dev)

    vp0 = (torch.randn(b, h, D_STATE, device=dev, generator=gen) * 0.2).requires_grad_(True)
    jp0 = (torch.randn(b, h, D_STATE, K_STAGES, device=dev, generator=gen) * 0.1).requires_grad_(True)
    eye_k = torch.eye(K_STAGES, device=dev)
    ll0 = (eye_k.view(1, 1, K_STAGES, K_STAGES).expand(b, h, K_STAGES, K_STAGES) * gamma_prior).clone()
    mu0 = (torch.randn(b, h, K_STAGES, device=dev, generator=gen) * 0.2).requires_grad_(True)
    lam0 = (eye_k.view(1, 1, K_STAGES, K_STAGES).expand(b, h, K_STAGES, K_STAGES) * gamma_prior).clone().requires_grad_(True)
    el0 = torch.cat([mu0.unsqueeze(-2), torch.zeros(b, h, K_CAB - 1, K_STAGES, device=dev)], dim=-2)
    st0 = torch.ones(b, h, dtype=torch.bool, device=dev)

    gb0 = torch.zeros_like(el0)
    dp0 = torch.zeros(b, h, K_CAB, device=dev)
    dp0[:, :, 0] = 1.0
    lam0_slots = lam0.unsqueeze(2).expand(b, h, K_CAB, K_STAGES, K_STAGES).contiguous()

    out_127 = persistent_cabinet_v127_autograd(
        v_seq=v_seq, v0_seq=v0_seq, erase_logit=erase_logit, p_anc=p_anc,
        c_cb=c_cb, p_cb=p_cb, phi=phi, psi=psi, route_lie=route_lie, a_t=a_1,
        k_t=k_t, q_t=q_t, v_t=v_t, z_slot=z_slot, w_kv=w_kv_0, gamma_t=gam_0, u_slot=u_slot,
        K_mem_0=km0, V_mem_0=vm0, valid_blk=valid_blk,
        torus_theta=torus_theta, g_roots=g_roots_p, w_xattn_q=wxq, w_xattn_k=wxk, w_xattn_v=wxv,
        gamma_attn=gam, theta_q=tq,
        init_state=(el0, mu0, lam0, vp0, jp0, st0),
        gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
    )
    out_snap = persistent_cabinet_snap_autograd(
        v_seq=v_seq, v0_seq=v0_seq, alpha=alpha, erase_logit=erase_logit, p_anc=p_anc,
        route_st=route_lie, valid_blk=valid_blk, torus_theta=torus_theta, g_roots=g_roots_p,
        w_xattn_q=wxq, w_xattn_k=wxk, w_xattn_v=wxv, gamma_attn=gam, theta_q=tq,
        eta_crys=None, c_cb=c_cb, p_cb=p_cb, phi=phi, psi=psi, beta=a_1.unsqueeze(-1),
        init_state=(el0, lam0_slots, gb0, vp0, jp0, dp0, lam0, st0),
        use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_congruent_decay=True,
        use_cayley_schur=True, use_josephson_snap=False, use_bilinear_coupling=True,
        control_mode=False, n_iters=1,
        gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
    )

    pairs = [
        ("v_hat_seq", out_127[0], out_snap[0]),
        ("mu_T", out_127[3], out_snap[4][:, :, 0]),
        ("lam_T", out_127[4], out_snap[5][:, :, 0]),
        ("v_prev_T", out_127[9], out_snap[7]),
        ("jac_prev_T", out_127[10], out_snap[8]),
    ]
    fwd_diffs = {nm: float(torch.amax((a - b_t).abs()).item()) for nm, a, b_t in pairs}
    max_fwd_diff = _largest(fwd_diffs.values())

    ws = [torch.randn(a.shape, device=dev, generator=gen) * 0.2 for _, a, _ in pairs]
    loss_127 = sum((a * w).sum() for (_, a, _), w in zip(pairs, ws))
    loss_snap = sum((b_t * w).sum() for (_, _, b_t), w in zip(pairs, ws))

    shared_inps = [
        v_seq, v0_seq, erase_logit, p_anc, torus_theta, g_roots_p,
        wxq, wxk, wxv, gam, tq, c_cb, p_cb, phi, psi, vp0, jp0, mu0, lam0,
    ]
    shared_nms = [
        "v_seq", "v0_seq", "erase_logit", "p_anc", "torus_theta", "g_roots",
        "wxq", "wxk", "wxv", "gamma_attn", "theta_q", "c_cb", "p_cb", "phi", "psi",
        "vp0", "jp0", "mu0", "lam0",
    ]
    g_127 = torch.autograd.grad(loss_127, shared_inps)
    g_snap = torch.autograd.grad(loss_snap, shared_inps)
    worst_rel = 0.0
    min_cos = 1.0
    worst_param = ""
    for nm, g1, g2 in zip(shared_nms, g_127, g_snap):
        rel, cos = _grad_rel_err(g2, g1)
        if g2.norm().item() >= 1e-3 and rel > worst_rel:
            worst_rel = rel
            worst_param = nm
        if cos < min_cos:
            min_cos = cos

    # Also verify alpha_kv = 0 disables KV output in layer forward
    layer_chk = IMMUnifiedSingleKernelLayerV127(64, 1, 155).to(dev)
    layer_chk.post_init_layer()
    with torch.no_grad():
        layer_chk.alpha_kv_raw.fill_(-50.0)
        h_test = torch.randn(2, 8, 64, device=dev, generator=gen)
        vb_test = torch.ones(2, 8, dtype=torch.bool, device=dev)
        _ = layer_chk(h_test, vb_test)
        assert layer_chk._last_kv_out is not None
        kv_zero_max = float(layer_chk._last_kv_out.abs().amax().item())

    passed = (max_fwd_diff < 1e-5) and (worst_rel < 1e-5) and (min_cos >= 0.999999) and (kv_zero_max < 1e-12)
    return {
        "passed": bool(passed),
        "max_fwd_diff": max_fwd_diff,
        "fwd_diffs": fwd_diffs,
        "max_rel_grad_err": worst_rel,
        "worst_param": worst_param,
        "min_grad_cos": min_cos,
        "alpha_kv_zero_max_out": kv_zero_max,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def run_probe2_mup_dual_gpu(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 2: Dual-GPU kernel parity, init mean(a_t) in [0.65, 0.78], grad_norm(kv_wk)>1e-4 ALL layers, <12% spread, 0/1000 locked."""
    t0 = time.perf_counter()
    lr_base = float(gates.get("lr_base", 0.0028))
    a_shared_power = float(gates.get("a_shared_power", 0.5))
    bs = int(gates.get("block_size", 16))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("beta_sparsity_weight", 0.003))
    b_a_head_init = float(gates.get("b_a_head_init", 0.20))

    # 2a. Dual-GPU kernel parity verification
    kernel_parity: dict[str, Any] = {}
    n_gpus = torch.cuda.device_count()
    gpu_ids = [0, 1] if n_gpus >= 2 else [dev.index or 0]
    for gid in gpu_ids:
        d_i = torch.device(f"cuda:{gid}")
        kp = verify_kernel_parity_v127(d_i)
        kernel_parity[f"cuda:{gid}"] = {
            "device": kp["device_name"],
            "capability": kp["capability"],
            "ast_violations": kp["ast"]["violation_count"],
            "fp64_max_fwd": _largest([c["fwd_diff"] for c in kp["fp64_parity"]]),
            "fp64_max_rel_grad": _largest([c["max_rel_grad"] for c in kp["fp64_parity"]]),
            "fp64_min_cos": _smallest([c["min_cos"] for c in kp["fp64_parity"]]),
            "repeat_diff": kp["repeat_diff"],
            "no_grad_ckpt_bytes": kp["no_grad_ckpt_bytes"],
        }
    torch.cuda.set_device(dev)

    # 2b. Step-0 gradient flow on ALL layers across all 4 unified tiers + Core_88k (grad_norm(kv_wk) > 1e-4!)
    configure_determinism(209)
    seq_512 = torch.randint(4, 2000, (4, 512), device=dev, dtype=torch.int64)
    tgt_512 = torch.arange(4, device=dev, dtype=torch.int64) % 6
    grad_512: dict[str, Any] = {}
    all_step0_ok = True
    for tier_name in ("S_250k", "M_1M", "L_4M", "XL_10M"):
        configure_determinism(209)
        m512 = build_v127_model("IMM-v127", tier_name, gates, device=dev, task="babilong", block_size_override=bs)
        assert isinstance(m512, IMMUnifiedV127Model)
        m512.train()
        m512.zero_grad(set_to_none=True)
        lg512 = m512.forward_babilong(seq_512)
        loss512 = F.cross_entropy(lg512, tgt_512) + aux_w * compute_aux_mse_v127(m512) + beta_w * m512._last_a_mean
        loss512.backward()
        was_norms = [float(l.w_a_shared.grad.norm().item()) if l.w_a_shared.grad is not None else 0.0 for l in m512.layers]
        tq_norms = [float(l.theta_q.grad.norm().item()) if l.theta_q.grad is not None else 0.0 for l in m512.layers]
        kv_wk_norms = [float(l.kv_wk.weight.grad.norm().item()) if l.kv_wk.weight.grad is not None else 0.0 for l in m512.layers]
        kv_wv_norms = [float(l.kv_wv.weight.grad.norm().item()) if l.kv_wv.weight.grad is not None else 0.0 for l in m512.layers]
        akv_norms = [float(l.alpha_kv_raw.grad.norm().item()) if l.alpha_kv_raw.grad is not None else 0.0 for l in m512.layers]
        if any(v <= 1e-4 or not math.isfinite(v) for v in kv_wk_norms):
            all_step0_ok = False
        if any(v <= 0.0 or not math.isfinite(v) for v in was_norms + tq_norms + kv_wv_norms + akv_norms):
            all_step0_ok = False
        grad_512[tier_name] = {
            "w_a_shared_grad_norms": was_norms,
            "theta_q_grad_norms": tq_norms,
            "kv_wk_grad_norms": kv_wk_norms,
            "kv_wv_grad_norms": kv_wv_norms,
            "alpha_kv_grad_norms": akv_norms,
        }
        del m512
        torch.cuda.empty_cache()

    # Also Core_88k step-0 grad_norm(kv_wk) > 1e-4
    configure_determinism(209)
    mc0 = build_v127_model("IMM-v127-Core", "Core_88k", gates, device=dev)
    assert isinstance(mc0, IMMCoreV127Model)
    mc0.train()
    x_c0 = torch.randint(10, 60, (8, 16, 16), device=dev, dtype=torch.int64)
    rm_c0 = torch.zeros(8, 16, device=dev, dtype=torch.bool)
    y_c0 = torch.randint(0, 8, (8, 16), device=dev, dtype=torch.int64)
    lg_c0 = mc0.forward_stream(x_c0, rm_c0)
    loss_c0 = F.cross_entropy(lg_c0.reshape(-1, 8), y_c0.reshape(-1)) + aux_w * compute_aux_mse_v127(mc0) + beta_w * mc0._last_a_mean
    loss_c0.backward()
    core_kv_wk = [float(l.kv_wk.weight.grad.norm().item()) if l.kv_wk.weight.grad is not None else 0.0 for l in mc0.layers]
    if any(v <= 1e-4 or not math.isfinite(v) for v in core_kv_wk):
        all_step0_ok = False
    grad_512["Core_88k"] = {"kv_wk_grad_norms": core_kv_wk}
    del mc0
    torch.cuda.empty_cache()

    # 2c. muP width-invariance across ALL 4 tiers S_250k..XL_10M (< 12% spread)
    b_sz, t_blk = 16, 8
    n_probe_seeds = 16
    width_records: dict[str, Any] = {}
    preact_vals, a_std_vals, grad_norm_vals, h_rms_vals = [], [], [], []
    saturated_heads_total = 0

    for tier_name in ("S_250k", "M_1M", "L_4M", "XL_10M"):
        tcfg = gates["tiers"][tier_name]
        d_model = int(tcfg["d_model"])
        h_cab = int(tcfg["H_cab"])
        pas, sbs, mbs, gns, hrs = [], [], [], [], []
        tier_sat = 0

        for sd in range(201, 201 + n_probe_seeds):
            configure_determinism(sd)
            mod = build_v127_model("IMM-v127", tier_name, gates, device=dev, task="babilong", block_size_override=bs)
            assert isinstance(mod, IMMUnifiedV127Model)
            mod.train()
            opt = build_mup_optimizer_v127(mod, lr_base=lr_base, weight_decay=0.01, a_shared_power=a_shared_power)
            last_gn = 0.0
            step0_gn = 0.0
            for step in range(5):
                gen = torch.Generator(device=dev).manual_seed(sd * 100 + step)
                h_blk = torch.randn(b_sz, t_blk, d_model, device=dev, generator=gen)
                vb = torch.ones(b_sz, t_blk, dtype=torch.bool, device=dev)
                tg = torch.randint(0, 6, (b_sz,), device=dev, generator=gen)
                opt.zero_grad(set_to_none=True)
                h_out, _, a_m = mod._run_stack(h_blk, vb)
                assert mod.bb_head is not None
                logits = mod.bb_head(mod.ln_out(h_out[:, -1]))
                loss = F.cross_entropy(logits, tg) + aux_w * compute_aux_mse_v127(mod) + beta_w * a_m
                loss.backward()
                sq_sum = h_blk.new_zeros(())
                for lyr in mod.layers:
                    assert isinstance(lyr, IMMUnifiedSingleKernelLayerV127)
                    g_sh = lyr.w_a_shared.grad
                    g_hd = lyr.w_a_head.grad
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
                assert isinstance(lyr0, IMMUnifiedSingleKernelLayerV127)
                assert lyr0._last_a_t is not None and lyr0._last_a_preact is not None
                a_np = lyr0._last_a_t.cpu().numpy()
                preact_np = lyr0._last_a_preact.cpu().numpy()
                pas.append(float(np.abs(preact_np).mean()))
                sbs.append(float(a_np.std(ddof=1)))
                mbs.append(float(a_np.mean()))
                gns.append(step0_gn)
                hrs.append(float(torch.sqrt((h_out_ev * h_out_ev).mean()).item()))
                head_means = a_np.mean(axis=(0, 2)).tolist()
                tier_sat += sum(1 for hm in head_means if hm < 0.02 or hm > 0.95)
            del mod
            torch.cuda.empty_cache()

        saturated_heads_total += tier_sat
        preact_vals.append(float(np.mean(pas)))
        a_std_vals.append(float(np.mean(sbs)))
        grad_norm_vals.append(float(np.mean(gns)))
        h_rms_vals.append(float(np.mean(hrs)))
        width_records[tier_name] = {
            "d_model": d_model,
            "H_cab": h_cab,
            "mean_abs_a_preact": preact_vals[-1],
            "std_a_t": a_std_vals[-1],
            "mean_a_t": float(np.mean(mbs)),
            "grad_norm_w_a_step0": grad_norm_vals[-1],
            "grad_norm_w_a_step4": float(last_gn),
            "h_out_rms": h_rms_vals[-1],
            "saturated_heads": int(tier_sat),
        }

    spreads = {
        "mean_abs_a_preact_spread_pct": _spread_pct(preact_vals),
        "std_a_t_spread_pct": _spread_pct(a_std_vals),
        "grad_norm_w_a_spread_pct": _spread_pct(grad_norm_vals),
        "h_out_rms_spread_pct": _spread_pct(h_rms_vals),
    }
    width_pass = _largest(spreads.values()) < 12.0 and saturated_heads_total == 0

    # 2d. 1,000-init open-gate sweep across widths {64, 128, 256, 384}
    n_inits_per_width = 250
    locked_low = 0
    locked_high = 0
    init_a_means: list[float] = []
    step5_a_means: list[float] = []
    for w_idx, (d_m, h_c) in enumerate(((64, 2), (128, 4), (256, 4), (384, 8))):
        m_d = float(d_m) / 64.0
        lr_w_sh = lr_base / (m_d ** a_shared_power)
        g_gen = torch.Generator(device=dev).manual_seed(7000 + w_idx)
        h_syn = torch.randn(n_inits_per_width, 8, 8, d_m, device=dev, generator=g_gen)
        u_syn = torch.randn(n_inits_per_width, 8, h_c, 8, 32, device=dev, generator=g_gen)
        h_norm = F.layer_norm(h_syn, (d_m,), None, None, 1e-5)
        u_norm = F.layer_norm(u_syn.transpose(2, 3), (h_c, 32), None, None, 1e-5).transpose(2, 3)

        w_sh = (0.25 * torch.randn(n_inits_per_width, d_m, 1, device=dev, generator=g_gen)).requires_grad_(True)
        w_hd = (0.05 * torch.randn(n_inits_per_width, h_c, 32, device=dev, generator=g_gen)).requires_grad_(True)
        b_ah = torch.full((n_inits_per_width, h_c), b_a_head_init, device=dev, requires_grad=True)
        opt_i = torch.optim.AdamW(
            [
                {"params": [w_sh], "lr": lr_w_sh, "weight_decay": 0.01},
                {"params": [w_hd], "lr": lr_base, "weight_decay": 0.01},
                {"params": [b_ah], "lr": lr_base, "weight_decay": 0.0},
            ]
        )
        proj_tgt = torch.randn(n_inits_per_width, 8, h_c, 8, device=dev, generator=g_gen) * 0.2

        with torch.no_grad():
            z0 = (torch.einsum("nbtd,ndi->nbti", h_norm, w_sh) / math.sqrt(64.0)).squeeze(-1).unsqueeze(2)
            zh0 = torch.einsum("nbhtd,nhd->nbht", u_norm, w_hd) / math.sqrt(32.0)
            u0 = z0 / math.sqrt(m_d) + zh0 + b_ah.view(n_inits_per_width, 1, h_c, 1) + 0.75
            s0 = 0.5 * (1.0 + u0 * torch.rsqrt(1.0 + u0 * u0))
            init_a_means.extend((s0 * s0).mean(dim=(1, 2, 3)).cpu().tolist())

        for _ in range(5):
            opt_i.zero_grad(set_to_none=True)
            z_s = (torch.einsum("nbtd,ndi->nbti", h_norm, w_sh) / math.sqrt(64.0)).squeeze(-1).unsqueeze(2)
            z_h = torch.einsum("nbhtd,nhd->nbht", u_norm, w_hd) / math.sqrt(32.0)
            u_t = z_s / math.sqrt(m_d) + z_h + b_ah.view(n_inits_per_width, 1, h_c, 1) + 0.75
            s_t = 0.5 * (1.0 + u_t * torch.rsqrt(1.0 + u_t * u_t))
            a_t = s_t * s_t
            loss_vec = ((a_t - (0.70 + proj_tgt)) ** 2).mean(dim=(1, 2, 3))
            loss_vec.sum().backward()
            opt_i.step()

        with torch.no_grad():
            z_s = (torch.einsum("nbtd,ndi->nbti", h_norm, w_sh) / math.sqrt(64.0)).squeeze(-1).unsqueeze(2)
            z_h = torch.einsum("nbhtd,nhd->nbht", u_norm, w_hd) / math.sqrt(32.0)
            u_t = z_s / math.sqrt(m_d) + z_h + b_ah.view(n_inits_per_width, 1, h_c, 1) + 0.75
            s_t = 0.5 * (1.0 + u_t * torch.rsqrt(1.0 + u_t * u_t))
            a_end = (s_t * s_t).mean(dim=(1, 2, 3))
            locked_low += int((a_end < 0.02).sum().item())
            locked_high += int((a_end > 0.95).sum().item())
            step5_a_means.extend(a_end.cpu().tolist())

    init_mean = float(np.mean(init_a_means))
    sweep_pass = (locked_low == 0) and (locked_high == 0) and (0.65 <= init_mean <= 0.78)
    return {
        "passed": bool(all_step0_ok and width_pass and sweep_pass),
        "dual_gpu_kernel_parity": kernel_parity,
        "grads_step0_ok": bool(all_step0_ok),
        "grads_step0": grad_512,
        "width_pass": bool(width_pass),
        "sweep_pass": bool(sweep_pass),
        "by_tier": width_records,
        "spreads_pct": spreads,
        "saturated_heads_total": int(saturated_heads_total),
        "init_sweep_1000": {
            "n_inits": 1000,
            "locked_low_lt_0_02": int(locked_low),
            "locked_high_gt_0_95": int(locked_high),
            "init_a_mean": init_mean,
            "init_a_amin": _smallest(init_a_means),
            "init_a_amax": _largest(init_a_means),
            "step5_a_amin": _smallest(step5_a_means),
            "step5_a_amax": _largest(step5_a_means),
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


def run_probe3_parity_o1_and_32k(gates: dict[str, Any], dev_default: torch.device) -> dict[str, Any]:
    """Probe 3: 5-tier ±3% non_emb parity, AST clean, O(1)=2080*H*L, future_peek==0.0, L_4M 32k B=1 <= 125ms/q on RTX 3060."""
    t0 = time.perf_counter()
    configure_determinism(209)
    bs = int(gates.get("block_size", 16))
    ctrl_bs = int(gates.get("control_block_size", 32))

    ast_models = check_ast_zero_scaffold_v127_models()

    iso_params: dict[str, dict[str, Any]] = {}
    for tier_name, arms in (
        ("Core_88k", ("IMM-v127-Core", "J2-Ref", "GatedDeltaNetCoreSnapModel", "CausalTFRoPECoreSnapModel")),
        ("S_250k", ("IMM-v127", "IMM-v123-Control", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("M_1M", ("IMM-v127", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("L_4M", ("IMM-v127", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("XL_10M", ("IMM-v127", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
    ):
        iso_params[tier_name] = {}
        band = tuple(gates["tiers"][tier_name]["band"])
        for arm in arms:
            enf = arm != "IMM-v123-Control"
            m = build_v127_model(arm, tier_name, gates, device="cpu", task="babilong", enforce_band=enf)
            bd = assert_model_parity_v127(m, f"{tier_name}/{arm}", band if enf else None, 64, 32)
            iso_params[tier_name][arm] = bd

    o1_lengths = (64, 512, 2048, 8192, 32768)
    o1_by_tier: dict[str, list[int]] = {}
    byte_diffs: list[int] = []
    for tn in ("Core_88k", "S_250k", "M_1M", "L_4M", "XL_10M"):
        tcfg = gates["tiers"][tn]
        vals = [compute_o1_state_bytes_v127(int(tcfg["H_cab"]), int(tcfg.get("L_cab", 2))) for _ in o1_lengths]
        o1_by_tier[tn] = vals
        byte_diffs.append(_largest_int(vals) - _smallest_int(vals))
    byte_diff = _largest_int(byte_diffs)

    # Causality, repeat determinism, and CUDA-vs-Eager parity (B<=2, T<=32 blocks -> 32*16=512 toks or T_blk=2*16=32 toks)
    seq_test = torch.randint(4, 2000, (2, 32 * 16), device=dev_default, dtype=torch.int64)
    seq_mut = seq_test.clone()
    seq_mut[:, 16 * 16 :] = torch.randint(4, 2000, (2, 16 * 16), device=dev_default, dtype=torch.int64)
    m_s = build_v127_model("IMM-v127", "S_250k", gates, device=dev_default, task="babilong", block_size_override=bs)
    assert isinstance(m_s, IMMUnifiedV127Model)
    m_s.eval()
    with torch.no_grad():
        st1 = m_s.encode_prefix(seq_test[:, : 16 * 16])
        st2 = m_s.encode_prefix(seq_mut[:, : 16 * 16])
        fp_max = float((st1["mu_slots"] - st2["mu_slots"]).abs().amax().item())
        lg1 = m_s.forward_babilong(seq_test)
        lg2 = m_s.forward_babilong(seq_test)
        rep_diff = float((lg1 - lg2).abs().amax().item())
        lg_ea = m_s.forward_babilong(seq_test, eager_reference=True)
        cu_ea_diff = float((lg1 - lg_ea).abs().mean().item())
    del m_s
    torch.cuda.empty_cache()

    # 32k B=1 / B=4 throughput on RTX 3060 (cuda:1 if available, else dev_default)
    bench_dev = torch.device("cuda:1") if torch.cuda.device_count() >= 2 else dev_default
    torch.cuda.set_device(bench_dev)
    t_tok = 32768
    inp_b1 = torch.randint(4, 2000, (1, t_tok), device=bench_dev, dtype=torch.int64)
    inp_b4 = torch.randint(4, 2000, (4, t_tok), device=bench_dev, dtype=torch.int64)
    timings_32k: dict[str, Any] = {}
    any_oom = False
    for label, tier_n, arm_n, bs_u in (
        ("S250k_IMM-v127", "S_250k", "IMM-v127", bs),
        ("S250k_IMM-v123-Control", "S_250k", "IMM-v123-Control", ctrl_bs),
        ("M1M_IMM-v127", "M_1M", "IMM-v127", bs),
        ("L4M_IMM-v127", "L_4M", "IMM-v127", bs),
        ("L4M_GatedDeltaNet-Fair", "L_4M", "GatedDeltaNet-Fair", bs),
        ("L4M_CausalTF-RoPE-Fair", "L_4M", "CausalTF-RoPE-Fair", bs),
        ("XL10M_IMM-v127", "XL_10M", "IMM-v127", bs),
    ):
        mod = build_v127_model(
            arm_n, tier_n, gates, device=bench_dev, task="babilong", block_size_override=bs_u, enforce_band=(arm_n != "IMM-v123-Control")
        )
        r_b1 = _time_32k_forward(mod, inp_b1, bench_dev)
        r_b4 = _time_32k_forward(mod, inp_b4, bench_dev)
        if r_b1["oom"] or r_b4["oom"]:
            any_oom = True
        timings_32k[label] = {"B1": r_b1, "B4": r_b4, "block_size": int(bs_u), "L_blk": int(t_tok // bs_u)}
        del mod
        torch.cuda.empty_cache()

    torch.cuda.set_device(dev_default)
    l4m_b1_ms_q = timings_32k["L4M_IMM-v127"]["B1"]["ms_per_query"]
    l4m_b4_ms_q = timings_32k["L4M_IMM-v127"]["B4"]["ms_per_query"]
    passed = (
        ast_models["passed"]
        and byte_diff == 0
        and fp_max == 0.0
        and rep_diff == 0.0
        and cu_ea_diff <= 5e-4
        and (not any_oom)
        and (l4m_b1_ms_q is not None and l4m_b1_ms_q <= 125.0)
        and (l4m_b4_ms_q is not None and l4m_b4_ms_q <= 125.0)
    )
    return {
        "passed": bool(passed),
        "ast_models_1_27": ast_models,
        "iso_params": iso_params,
        "o1_bytes": {
            **{tn: int(o1_by_tier[tn][0]) for tn in o1_by_tier},
            "byte_diff": int(byte_diff),
        },
        "future_peek_max": fp_max,
        "repeat_diff": rep_diff,
        "cuda_vs_eager_mean_diff": cu_ea_diff,
        "bench_device": torch.cuda.get_device_name(bench_dev),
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
    ent_a, ent_b, q_tok, rooms_base = 10, 11, 9, 100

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
    ops = torch.randint(0, 6, (b_sz, n_hops), device=dev, dtype=torch.int64, generator=gen)
    inp = torch.zeros((b_sz, n_hops, 6), device=dev, dtype=torch.int64)
    inp[:, :, 0] = 15
    inp[:, :, 1] = 20 + ops
    rm = torch.zeros((b_sz, n_hops), device=dev, dtype=torch.bool)
    states = [ops[:, 0].clone()]
    for t in range(1, n_hops):
        states.append(s3_table[states[-1], ops[:, t]])
    return inp, rm, torch.stack(states, dim=1)


def run_probe4_unified_toys(
    gates: dict[str, Any],
    dev: torch.device,
    eager_reference: bool = False,
) -> dict[str, Any]:
    """Probe 4A Sparse 2-entity+50 distractor (>95%) & 4B Dense 8-hop S_3 (>80% on BOTH Core_88k AND S_250k, <20s CUDA)."""
    assert not eager_reference, "Probe 4A/4B must run purely on CUDA kernel (zero eager training)"
    assert dev.type == "cuda", f"CUDA required, got {dev}"
    t0_all = time.perf_counter()
    bs = int(gates.get("block_size", 16))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("beta_sparsity_weight", 0.003))

    # 4A: Sparse 2-Entity + 50 distractors
    t0_a = time.perf_counter()
    configure_determinism(209)
    mod_a = build_v127_model("IMM-v127", "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
    assert isinstance(mod_a, IMMUnifiedV127Model)
    opt_a = build_mup_optimizer_v127(mod_a, lr_base=0.003, weight_decay=0.005)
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
        lg = mod_a.forward_babilong(bx, eager_reference=False)
        loss = F.cross_entropy(lg, by) + aux_w * compute_aux_mse_v127(mod_a) + beta_w * mod_a._last_a_mean
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod_a.parameters(), 1.0)
        opt_a.step()
        last_loss_a = float(loss.item())

        if step % 10 == 0:
            mod_a.eval()
            with torch.no_grad():
                v_lg = mod_a.forward_babilong(val_x_a, eager_reference=False)
                v_acc = float((v_lg.argmax(dim=-1) == val_y_a).float().mean().item())
            if v_acc > best_acc_a:
                best_acc_a = v_acc
            if steps_95 < 0 and v_acc > 0.95:
                steps_95 = step
                break

    mod_a.eval()
    with torch.no_grad():
        g_stats = mod_a.extract_gate_stats(val_x_a, eager_reference=False)
        a_v = g_stats["a_mean"]
        ent_idx = [0, 1, 27]
        dist_idx = [i for i in range(2, 53) if i != 27]
        a_sep = float(a_v[:, ent_idx].mean().item() - a_v[:, dist_idx].mean().item())
    wall_a = float(time.perf_counter() - t0_a)
    del mod_a
    torch.cuda.empty_cache()

    # 4B: Dense 8-hop non-Abelian S_3 on S_250k
    t0_b = time.perf_counter()
    configure_determinism(209)
    mod_b = build_v127_model("IMM-v127", "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
    assert isinstance(mod_b, IMMUnifiedV127Model)
    opt_b = build_mup_optimizer_v127(mod_b, lr_base=0.003, weight_decay=0.005)
    s3_table = _build_s3_cayley_table(dev)
    g_tr_b = torch.Generator(device=dev).manual_seed(30401)
    g_val_b = torch.Generator(device=dev).manual_seed(30402)
    val_x_b, val_y_b = _make_dense_s3_8hop_batch(256, bs, dev, g_val_b, s3_table, n_hops=8)

    best_acc_b = 0.0
    steps_80_s = -1
    last_loss_b = 0.0
    for step in range(1, 551):
        mod_b.train()
        bx, by = _make_dense_s3_8hop_batch(64, bs, dev, g_tr_b, s3_table, n_hops=8)
        opt_b.zero_grad(set_to_none=True)
        h_blk, valid_blk, _ = mod_b.encode_blocks(bx)
        h_out, _, a_m = mod_b._run_stack(h_blk, valid_blk, eager_reference=False)
        assert mod_b.bb_head is not None
        lg_seq = mod_b.bb_head(mod_b.ln_out(h_out))
        loss = F.cross_entropy(lg_seq.reshape(-1, 6), by.reshape(-1)) + aux_w * compute_aux_mse_v127(mod_b) + beta_w * a_m
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod_b.parameters(), 1.0)
        opt_b.step()
        last_loss_b = float(loss.item())

        if step % 15 == 0:
            mod_b.eval()
            with torch.no_grad():
                v_lg = mod_b.forward_babilong(val_x_b, eager_reference=False)
                v_acc = float((v_lg.argmax(dim=-1) == val_y_b[:, -1]).float().mean().item())
            if v_acc > best_acc_b:
                best_acc_b = v_acc
            if steps_80_s < 0 and v_acc > 0.80:
                steps_80_s = step
                break
    wall_b_s250k = float(time.perf_counter() - t0_b)
    del mod_b
    torch.cuda.empty_cache()

    # 4B: Dense 8-hop non-Abelian S_3 on Core_88k (L_cab=1)
    t_c0 = time.perf_counter()
    configure_determinism(209)
    mc = build_v127_model("IMM-v127-Core", "Core_88k", gates, device=dev)
    assert isinstance(mc, IMMCoreV127Model)
    oc = build_mup_optimizer_v127(mc, lr_base=0.003, weight_decay=0.001)
    gc_tr = torch.Generator(device=dev).manual_seed(30501)
    gc_val = torch.Generator(device=dev).manual_seed(30502)
    vc_x, vc_rm, vc_y = _make_dense_s3_8hop_core_batch(256, dev, gc_val, s3_table, n_hops=8)
    best_c = 0.0
    steps_80_c = -1
    for stp in range(1, 451):
        mc.train()
        bx_c, rm_c, by_c = _make_dense_s3_8hop_core_batch(64, dev, gc_tr, s3_table, n_hops=8)
        oc.zero_grad(set_to_none=True)
        lg_c = mc.forward_stream(bx_c, rm_c, eager_reference=False)[:, :, :6]
        lc = F.cross_entropy(lg_c.reshape(-1, 6), by_c.reshape(-1)) + aux_w * compute_aux_mse_v127(mc) + beta_w * mc._last_a_mean
        lc.backward()
        torch.nn.utils.clip_grad_norm_(mc.parameters(), 1.0)
        oc.step()
        if stp % 15 == 0:
            mc.eval()
            with torch.no_grad():
                vacc = float((mc.forward_stream(vc_x, vc_rm, eager_reference=False)[:, -1, :6].argmax(dim=-1) == vc_y[:, -1]).float().mean().item())
            if vacc > best_c:
                best_c = vacc
            if steps_80_c < 0 and vacc > 0.80:
                steps_80_c = stp
                break
    wall_b_core = float(time.perf_counter() - t_c0)
    del mc
    torch.cuda.empty_cache()

    pass_a = (best_acc_a > 0.95) and (steps_95 > 0) and (wall_a < 20.0)
    pass_b_s = (best_acc_b > 0.80) and (steps_80_s > 0) and (wall_b_s250k < 20.0)
    pass_b_c = (best_c > 0.80) and (steps_80_c > 0) and (wall_b_core < 20.0)
    return {
        "passed": bool(pass_a and pass_b_s and pass_b_c),
        "probe4a_sparse_two_entity": {
            "passed": bool(pass_a),
            "n_noise_blocks": 50,
            "beta_sparsity_weight": beta_w,
            "aux_mse_weight": aux_w,
            "best_val_acc": float(best_acc_a),
            "steps_to_gt_95": int(steps_95),
            "a_sep": a_sep,
            "last_train_loss": float(last_loss_a),
            "wall_clock_s": wall_a,
        },
        "probe4b_dense_nonabelian": {
            "passed": bool(pass_b_s and pass_b_c),
            "n_hops": 8,
            "group": "S_3",
            "s_250k": {
                "passed": bool(pass_b_s),
                "best_val_acc": float(best_acc_b),
                "steps_to_gt_80": int(steps_80_s),
                "last_train_loss": float(last_loss_b),
                "wall_clock_s": wall_b_s250k,
            },
            "core_88k": {
                "passed": bool(pass_b_c),
                "best_val_acc": float(best_c),
                "steps_to_gt_80": int(steps_80_c),
                "wall_clock_s": wall_b_core,
            },
        },
        "wall_clock_s": float(time.perf_counter() - t0_all),
    }


def run_probe5a_core_val(
    gates: dict[str, Any],
    dev: torch.device,
    eager_reference: bool = False,
) -> dict[str, Any]:
    """Probe 5a: seed=209 Core_88k VAL-ONLY (ZERO test access, zero eager) + full diagnostics_1_27."""
    assert not eager_reference, "Probe 5a must run purely on CUDA kernel"
    assert dev.type == "cuda", f"CUDA required, got {dev}"
    t0 = time.perf_counter()
    seed = 209
    configure_determinism(seed)
    enforce_strict_fp32()

    suite = build_stress_suite(seed)
    val_in = {sk: prepare_stress_inputs(suite[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    core_mod = build_v127_model("IMM-v127-Core", "Core_88k", gates, device=dev)
    assert isinstance(core_mod, IMMCoreV127Model)
    core_tr_log = _train_core_arm_127(
        core_mod, "IMM-v127-Core", suite, seed, 1000, gates, dev, smoke=False, collect_dynamics=True
    )
    core_mod.eval()
    val_outs = {
        sk: _eval_core_model(core_mod, "IMM-v127-Core", val_in[sk]["stream_tokens"], val_in[sk]["reset_mask"])
        for sk in ("S1", "S2", "S3", "S4")
    }
    val_sl = _val_slices_from_outs(suite, val_outs)
    core_val_comp = float(_composite_score(val_sl))
    val_logits_np = {sk: val_outs[sk]["logits"] for sk in ("S1", "S2", "S3", "S4")}
    core_diag = extract_core_diagnostics_v127(core_mod, suite, val_in, val_logits_np, dev)
    del core_mod
    torch.cuda.empty_cache()

    core_pass = core_val_comp >= 0.350
    return {
        "passed": bool(core_pass),
        "seed": seed,
        "device": torch.cuda.get_device_name(dev),
        "val_only_zero_test_access": True,
        "val_composite": core_val_comp,
        "threshold": 0.350,
        "val_slices": val_sl,
        "dynamics_curve": core_tr_log.get("dynamics_curve", []),
        "slot_health": core_diag["slot_health"],
        "error_taxonomy": core_diag["error_taxonomy"],
        "gate_stats": core_diag["gate_stats"],
        "train_log": {k: v for k, v in core_tr_log.items() if k != "dynamics_curve"},
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def run_probe5b_s250k_val(
    gates: dict[str, Any],
    dev: torch.device,
    eager_reference: bool = False,
) -> dict[str, Any]:
    """Probe 5b: seed=209 S_250k BABILong VAL-ONLY (ZERO test access, zero eager) + full diagnostics_1_27."""
    assert not eager_reference, "Probe 5b must run purely on CUDA kernel"
    assert dev.type == "cuda", f"CUDA required, got {dev}"
    t0 = time.perf_counter()
    seed = 209
    configure_determinism(seed)
    enforce_strict_fp32()

    ds = load_v1_27_datasets(gates)
    bs = int(gates.get("block_size", 16))
    bb_mod, bb_meta = _train_bb_model_core(
        "IMM-v127", "IMM-v127", "S_250k", bs, ds, seed, 10, gates, dev, smoke=False, collect_dynamics=True
    )
    assert isinstance(bb_mod, IMMUnifiedV127Model)
    bb_val_sh = ds["val_short_haystack"]
    bb_vsh_y = np.asarray([e.label for e in bb_val_sh], dtype=np.int64)
    vsh_lg = eval_neural_bb(bb_mod, bb_val_sh, dev, block_size=bs, batch_size=64)
    val_short_acc = float(nll_acc_from_logits(vsh_lg, bb_vsh_y)["acc"])

    bb_tr_labels = [e.label for e in ds["babilong"]["train"]]
    maj_cls = int(np.argmax(np.bincount(np.asarray(bb_tr_labels, dtype=np.int64), minlength=6)))
    diag = extract_babilong_diagnostics_v127(
        bb_mod, bb_val_sh, ds["room_token_patterns"], maj_cls, dev, block_size=bs, batch_size=64
    )
    del bb_mod
    torch.cuda.empty_cache()

    gs = diag["gate_stats"]
    mean_a_dist = float(gs["a_distractor_mean"])
    a_diff = float(gs["a_diff"])
    bb_pass = (val_short_acc >= 0.485) and (mean_a_dist <= 0.20) and (a_diff >= 0.25)
    return {
        "passed": bool(bb_pass),
        "seed": seed,
        "device": torch.cuda.get_device_name(dev),
        "val_only_zero_test_access": True,
        "val_short_acc": val_short_acc,
        "val_short_threshold": 0.485,
        "mean_a_distractor": mean_a_dist,
        "mean_a_distractor_max": 0.20,
        "a_diff_fact_minus_dist": a_diff,
        "a_diff_min": 0.25,
        "dynamics_curve": bb_meta.get("dynamics_curve", []),
        "slot_health": diag["slot_health"],
        "error_taxonomy": diag["error_taxonomy"],
        "gate_stats": gs,
        "train_meta": {k: v for k, v in bb_meta.items() if k != "dynamics_curve"},
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def append_revision_ledger(
    ledger_path: Path,
    probe_report: dict[str, Any],
    notes: str = "",
) -> dict[str, Any]:
    """Append-only revision ledger (rev_0, rev_1, rev_2 max; NEVER overwrite earlier revisions)."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        revisions = list(ledger.get("revisions", []))
    else:
        revisions = []

    rev_idx = len(revisions)
    if rev_idx >= 3:
        raise RuntimeError("Stage-0 revision budget exhausted (max 3 revisions: rev_0, rev_1, rev_2)")

    all_passed = bool(probe_report.get("all_probes_passed", False))
    total_gpu_s = float(sum(
        float(probe_report[k].get("wall_clock_s", 0.0))
        for k in (
            "probe1a_noop_persistence",
            "probe1b_j2_a1_limit",
            "probe2_mup_dual_gpu",
            "probe3_parity_o1_and_32k",
            "probe4_unified_toys",
            "probe5_val_only_benchmark",
        )
        if k in probe_report and isinstance(probe_report[k], dict)
    ))
    cum_gpu_s = sum(float(r.get("rev_gpu_wall_s", 0.0)) for r in revisions) + total_gpu_s

    rev_entry = {
        "revision": f"rev_{rev_idx}",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "all_probes_passed": all_passed,
        "rev_gpu_wall_s": total_gpu_s,
        "cumulative_gpu_wall_s": cum_gpu_s,
        "probe_status": {
            "1A": probe_report["probe1a_noop_persistence"]["passed"],
            "1B": probe_report["probe1b_j2_a1_limit"]["passed"],
            "2": probe_report["probe2_mup_dual_gpu"]["passed"],
            "3": probe_report["probe3_parity_o1_and_32k"]["passed"],
            "4A": probe_report["probe4_unified_toys"]["probe4a_sparse_two_entity"]["passed"],
            "4B": probe_report["probe4_unified_toys"]["probe4b_dense_nonabelian"]["passed"],
            "5a": probe_report["probe5_val_only_benchmark"]["core_88k"]["passed"],
            "5b": probe_report["probe5_val_only_benchmark"]["s_250k_babilong"]["passed"],
        },
        "notes": notes,
    }
    revisions.append(rev_entry)

    stage1_unlocked = bool(all_passed and cum_gpu_s <= 900.0)
    funnel_decision = "STAGE1_UNLOCKED" if stage1_unlocked else (
        "STAGE0_HARD_STOP" if (len(revisions) >= 3 or cum_gpu_s > 900.0) else "STAGE0_RETRY_AVAILABLE"
    )
    out_ledger = {
        "stage": "v1_27_stage0_revision_ledger",
        "max_revisions": 3,
        "max_gpu_wall_s": 900.0,
        "public_beat_claim": False,
        "is_general_model": False,
        "stage1_unlocked": stage1_unlocked,
        "funnel_decision": funnel_decision,
        "revisions": revisions,
    }
    ledger_path.write_text(json.dumps(out_ledger, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out_ledger


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 0 CUDA Probes 1A..5 for IMM v1.27")
    p.add_argument("--mode", default="all", choices=("all", "probes1to4", "probe5a", "probe5b", "assemble"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--notes", default="")
    p.add_argument("--part14-json", default="/tmp/imm_1_27_p14.json")
    p.add_argument("--part5a-json", default="/tmp/imm_1_27_p5a.json")
    p.add_argument("--part5b-json", default="/tmp/imm_1_27_p5b.json")
    args = p.parse_args()

    gates = json.loads(GATES_PATH.read_text(encoding="utf-8"))
    dev = set_device(args.device)
    assert dev.type == "cuda", f"CUDA required, got {dev}"

    if args.mode == "probe5a":
        p5a = run_probe5a_core_val(gates, dev)
        Path(args.part5a_json).write_text(json.dumps(p5a, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"[probe5a] passed={p5a['passed']} val_comp={p5a['val_composite']:.4f} wall={p5a['wall_clock_s']:.1f}s")
        return

    if args.mode == "probe5b":
        p5b = run_probe5b_s250k_val(gates, dev)
        Path(args.part5b_json).write_text(json.dumps(p5b, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(
            f"[probe5b] passed={p5b['passed']} bb_vsh={p5b['val_short_acc']:.4f} "
            f"a_dist={p5b['mean_a_distractor']:.4f} a_diff={p5b['a_diff_fact_minus_dist']:.4f} wall={p5b['wall_clock_s']:.1f}s"
        )
        return

    if args.mode in ("all", "probes1to4"):
        p1a = run_probe1a_noop_persistence(gates, dev)
        print(f"[probe1a] passed={p1a['passed']} zero={p1a['zero_max_drift']} leak={p1a['leak_max_drift']:.6f} min_eig={p1a['min_eig_lam']:.4f}", flush=True)

        p1b = run_probe1b_j2_a1_limit(gates, dev)
        print(f"[probe1b] passed={p1b['passed']} fwd={p1b['max_fwd_diff']:.3e} rel={p1b['max_rel_grad_err']:.3e} cos={p1b['min_grad_cos']:.8f}", flush=True)

        p2 = run_probe2_mup_dual_gpu(gates, dev)
        print(f"[probe2] passed={p2['passed']} init_a={p2['init_sweep_1000']['init_a_mean']:.4f} spreads={p2['spreads_pct']}", flush=True)

        p3 = run_probe3_parity_o1_and_32k(gates, dev)
        print(f"[probe3] passed={p3['passed']} l4m_b1={p3['timings_32k']['L4M_IMM-v127']['B1']['ms_per_query']:.2f}ms/q fp={p3['future_peek_max']}", flush=True)

        p4 = run_probe4_unified_toys(gates, dev)
        print(
            f"[probe4] passed={p4['passed']} 4a_acc={p4['probe4a_sparse_two_entity']['best_val_acc']:.4f} "
            f"4b_s={p4['probe4b_dense_nonabelian']['s_250k']['best_val_acc']:.4f} "
            f"4b_c={p4['probe4b_dense_nonabelian']['core_88k']['best_val_acc']:.4f}",
            flush=True,
        )

        p14_bundle = {
            "probe1a_noop_persistence": p1a,
            "probe1b_j2_a1_limit": p1b,
            "probe2_mup_dual_gpu": p2,
            "probe3_parity_o1_and_32k": p3,
            "probe4_unified_toys": p4,
        }
        Path(args.part14_json).write_text(json.dumps(p14_bundle, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.mode == "probes1to4":
            return
        p5a = run_probe5a_core_val(gates, dev)
        p5b = run_probe5b_s250k_val(gates, dev)
    else:
        p14_bundle = json.loads(Path(args.part14_json).read_text(encoding="utf-8"))
        p5a = json.loads(Path(args.part5a_json).read_text(encoding="utf-8"))
        p5b = json.loads(Path(args.part5b_json).read_text(encoding="utf-8"))

    p1a = p14_bundle["probe1a_noop_persistence"]
    p1b = p14_bundle["probe1b_j2_a1_limit"]
    p2 = p14_bundle["probe2_mup_dual_gpu"]
    p3 = p14_bundle["probe3_parity_o1_and_32k"]
    p4 = p14_bundle["probe4_unified_toys"]
    p5 = {
        "passed": bool(p5a["passed"] and p5b["passed"]),
        "seed": 209,
        "val_only_zero_test_access": True,
        "core_88k": p5a,
        "s_250k_babilong": p5b,
        "wall_clock_s": float(p5a["wall_clock_s"] + p5b["wall_clock_s"]),
    }

    all_passed = bool(p1a["passed"] and p1b["passed"] and p2["passed"] and p3["passed"] and p4["passed"] and p5["passed"])
    out = {
        "stage": "v1_27_napkin_probes",
        "device": device_report(),
        "public_beat_claim": False,
        "is_general_model": False,
        "all_probes_passed": all_passed,
        "probe1a_noop_persistence": p1a,
        "probe1b_j2_a1_limit": p1b,
        "probe2_mup_dual_gpu": p2,
        "probe3_parity_o1_and_32k": p3,
        "probe4_unified_toys": p4,
        "probe5_val_only_benchmark": p5,
    }
    ledger = append_revision_ledger(DEFAULT_LEDGER_PATH, out, notes=args.notes)
    out["stage1_unlocked"] = ledger["stage1_unlocked"]
    out["funnel_decision"] = ledger["funnel_decision"]
    DEFAULT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT_PATH.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[1.27-probes] unlocked={ledger['stage1_unlocked']} decision={ledger['funnel_decision']} "
        f"p1a={p1a['passed']} p1b={p1b['passed']} p2={p2['passed']} p3={p3['passed']} p4={p4['passed']} "
        f"p5a={p5a['passed']} p5b={p5b['passed']}"
    )


if __name__ == "__main__":
    main()
