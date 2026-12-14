"""Stage v1.37.1 Node 0 Parity Attribution & IEEE FP64 Ground-Truth Probe.

Measures:
1. Probe 1B (B=2, T=32, a_raw=1, W_kv2lie=0): Fused Node 0 FP32 vs IEEE FP64 ground truth AND vs J2 FP32.
2. Full Model IEEE FP64 ground truth (B=2, T_blk=32 -> T_tok=512) across S_250k..XL_10M vs Unfused FP32 (v1.36) vs Fused Node 0 FP32 (v1.37).
3. 3-way isolation across M_1M, L_4M, XL_10M (B=64, T_tok=512):
   (a) encode_dual fused [w_state; w_act] vs separate w_state(x), w_act(x)
   (b) 135-way u_seq GEMM vs 16 separate HeadLinears
   (c) cabinet_v137 4-bank contractions & accumulators vs v1.36 kernel + 5D einsums.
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
import copy
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_kernels.persistent_cabinet_snap_cuda import persistent_cabinet_snap_autograd
from imm_kernels.persistent_cabinet_v136_cuda import persistent_cabinet_v136_autograd
from imm_kernels.persistent_cabinet_v137_1_cuda import (
    D_KEY,
    D_STATE,
    D_VAL,
    K_CAB,
    K_STAGES,
    _grad_metrics,
    _materialize_5d_for_v136,
    persistent_cabinet_v137_1_autograd,
    reference_cabinet_v137_1_rollout,
)
from imm_v1_11_1_stress.stats_utils import configure_determinism, set_device
from imm_v1_37_1_scaling.micro_pools_1_37_1 import (
    compute_aux_mse_v137_1,
    compute_beta_sparsity_loss_v137_1,
    load_gates,
)
from imm_v1_37_1_scaling.models_1_37_1 import (
    IMMDualSpeedSingleKernelLayerV137_1,
    IMMDualSpeedV137_1Model,
    _alg_gate,
    _smooth_bounded_z_slot,
    build_v137_1_model,
    enforce_strict_fp32,
)

enforce_strict_fp32()

_MODEL_SIGNATURE = "Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)"


def _compare_grads(
    train_params: list[tuple[str, torch.nn.Parameter]],
    gr_ref: tuple[torch.Tensor | None, ...],
    gr_got: tuple[torch.Tensor | None, ...],
) -> dict[str, Any]:
    worst_rel = 0.0
    worst_param = ""
    worst_abs_all = 0.0
    worst_abs_small = 0.0
    min_cos = 1.0
    rows: list[dict[str, Any]] = []
    for (nm, _), g_ref, g_got in zip(train_params, gr_ref, gr_got):
        if g_ref is None or g_got is None:
            assert (g_ref is None) == (g_got is None), f"Grad presence mismatch on {nm}"
            continue
        abs_d, rel_n, cos, rn = _grad_metrics(g_ref, g_got)
        if abs_d > worst_abs_all:
            worst_abs_all = abs_d
        if cos < min_cos:
            min_cos = cos
        if rn >= 1e-3:
            if rel_n > worst_rel:
                worst_rel = rel_n
                worst_param = nm
            rows.append({
                "param": nm,
                "rel_err": float(rel_n),
                "abs_diff": float(abs_d),
                "ref_norm": float(rn),
                "cos": float(cos),
            })
        else:
            if abs_d > worst_abs_small:
                worst_abs_small = abs_d
    rows.sort(key=lambda r: r["rel_err"], reverse=True)
    return {
        "max_rel_grad_err": float(worst_rel),
        "worst_grad_param": worst_param,
        "max_abs_diff": float(worst_abs_all),
        "max_near_zero_grad_abs_diff": float(worst_abs_small),
        "min_grad_cos": float(min_cos),
        "top5_grad_diffs": rows[:5],
    }


def _probe1b_fp64_attribution(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    configure_determinism(209)
    gamma_prior = float(gates.get("gamma_prior", 0.3))
    lambda_eq = float(gates.get("lambda_eq", 0.30))
    damping = float(gates.get("damping", 0.02))
    temp_r = float(gates.get("temp_r", 4.0))
    b, h, t_len = 2, 4, 32

    gen = torch.Generator(device=dev).manual_seed(20902)
    v_seq = (torch.randn(b, h, t_len, D_STATE, device=dev, generator=gen) * 0.35).requires_grad_(True)
    v0_seq = (torch.randn(b, h, t_len, D_STATE, device=dev, generator=gen) * 0.35).requires_grad_(True)
    alpha = torch.ones(b, h, t_len, K_STAGES, device=dev)
    erase_logit = (torch.randn(b, h, t_len, K_STAGES, device=dev, generator=gen) * 0.5 - 1.5).requires_grad_(True)
    aw = torch.softmax(torch.randn(b, h, t_len, 8, device=dev, generator=gen), dim=-1).requires_grad_(True)
    anchor_bank = (torch.randn(h, 8, K_STAGES, D_STATE, device=dev, generator=gen) * 0.25).requires_grad_(True)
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
    pi_m = torch.softmax(torch.randn(b, h, t_len, 4, device=dev, generator=gen), dim=-1).requires_grad_(True)
    P_km = (torch.randn(h, 4, K_STAGES, D_STATE, device=dev, generator=gen) * 0.2).requires_grad_(True)
    phi_mix = torch.softmax(torch.randn(b, h, t_len, 8, device=dev, generator=gen), dim=-1).requires_grad_(True)
    psi_mix = torch.softmax(torch.randn(b, h, t_len, 8, device=dev, generator=gen), dim=-1).requires_grad_(True)
    phi_mat = (torch.randn(h, 8, K_STAGES, K_STAGES, device=dev, generator=gen) * 0.10).requires_grad_(True)
    psi_mat = (torch.randn(h, 8, K_STAGES, K_STAGES, device=dev, generator=gen) * 0.10).requires_grad_(True)
    a_1 = torch.ones(b, h, t_len, device=dev)

    z_patron = torch.zeros(b, h, t_len, device=dev)
    z_vip = torch.zeros(b, h, t_len, device=dev)
    z_turn = torch.zeros(b, h, t_len, device=dev)
    theta_C = torch.full((h,), math.log(2.25 / 5.75), device=dev)
    theta_kappa = torch.full((h,), math.log(math.expm1(2.00)), device=dev)
    theta_vip = torch.full((h,), math.log(math.expm1(2.20)), device=dev)
    eta_vip = torch.full((h,), 1.60, device=dev)
    b_bar = torch.full((h,), 0.25, device=dev)
    b_open = torch.full((h,), 0.35, device=dev)

    k_t = torch.randn(b, h, t_len, D_KEY, device=dev, generator=gen) * 0.4
    q_t = torch.randn(b, h, t_len, D_KEY, device=dev, generator=gen) * 0.4
    v_t = torch.randn(b, h, t_len, D_VAL, device=dev, generator=gen) * 0.3
    z_slot = torch.zeros(h, K_CAB, device=dev)
    z_read = torch.zeros(h, K_CAB, device=dev)
    theta_rho = torch.full((h,), math.log(4.0), device=dev)
    kappa_ptr = torch.full((h,), 1.25, device=dev)
    gam_0 = torch.zeros(h, device=dev)
    u_slot = torch.zeros(h, D_KEY, device=dev)
    w_kv2lie = torch.zeros(h, D_STATE, D_VAL, device=dev)
    km0 = torch.eye(K_CAB, D_KEY, device=dev).unsqueeze(0).expand(h, K_CAB, D_KEY).contiguous()
    vm0 = torch.zeros(h, K_CAB, D_VAL, device=dev)

    vp0 = (torch.randn(b, h, D_STATE, device=dev, generator=gen) * 0.2).requires_grad_(True)
    jp0 = (torch.randn(b, h, D_STATE, K_STAGES, device=dev, generator=gen) * 0.1).requires_grad_(True)
    eye_k = torch.eye(K_STAGES, device=dev)
    mu0 = (torch.randn(b, h, K_STAGES, device=dev, generator=gen) * 0.2).requires_grad_(True)
    lam0 = (eye_k.view(1, 1, K_STAGES, K_STAGES).expand(b, h, K_STAGES, K_STAGES) * gamma_prior).clone().requires_grad_(True)
    el0 = torch.cat([mu0.unsqueeze(-2), torch.zeros(b, h, K_CAB - 1, K_STAGES, device=dev)], dim=-2)
    st0 = torch.ones(b, h, dtype=torch.bool, device=dev)

    gb0 = torch.zeros_like(el0)
    dp0 = torch.zeros(b, h, K_CAB, device=dev)
    dp0[:, :, 0] = 1.0
    lam0_slots = lam0.unsqueeze(2).expand(b, h, K_CAB, K_STAGES, K_STAGES).contiguous()

    out_137 = persistent_cabinet_v137_1_autograd(
        v_seq=v_seq, v0_seq=v0_seq, erase_logit=erase_logit, aw=aw,
        c_cb=c_cb, pi_m=pi_m, alpha=alpha, phi_mix=phi_mix, psi_mix=psi_mix, route_lie=route_lie,
        z_patron=z_patron, z_vip=z_vip, z_turn=z_turn,
        theta_C=theta_C, theta_kappa=theta_kappa, theta_vip=theta_vip,
        eta_vip=eta_vip, b_bar=b_bar, b_open=b_open,
        k_t=k_t, q_t=q_t, v_t=v_t, z_slot=z_slot, z_read=z_read,
        theta_rho=theta_rho, kappa_ptr=kappa_ptr, gamma_t=gam_0, u_slot=u_slot,
        W_kv2lie=w_kv2lie, K_mem_0=km0, V_mem_0=vm0, valid_blk=valid_blk,
        torus_theta=torus_theta, g_roots=g_roots_p, w_xattn_q=wxq, w_xattn_k=wxk, w_xattn_v=wxv,
        gamma_attn=gam, theta_q=tq,
        anchor_bank=anchor_bank, P_km=P_km, phi_mat=phi_mat, psi_mat=psi_mat,
        a_raw_override=a_1,
        init_state=(el0, mu0, lam0, vp0, jp0, st0),
        gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, temp_r=temp_r, ckpt_stride=16,
        K_anchor=km0, rho_persist=1.0,
    )
    out_fp64 = reference_cabinet_v137_1_rollout(
        v_seq=v_seq, v0_seq=v0_seq, erase_logit=erase_logit, aw=aw,
        c_cb=c_cb, pi_m=pi_m, alpha=alpha, phi_mix=phi_mix, psi_mix=psi_mix, route_lie=route_lie,
        z_patron=z_patron, z_vip=z_vip, z_turn=z_turn,
        theta_C=theta_C, theta_kappa=theta_kappa, theta_vip=theta_vip,
        eta_vip=eta_vip, b_bar=b_bar, b_open=b_open,
        k_t=k_t, q_t=q_t, v_t=v_t, z_slot=z_slot, z_read=z_read,
        theta_rho=theta_rho, kappa_ptr=kappa_ptr, gamma_t=gam_0, u_slot=u_slot,
        W_kv2lie=w_kv2lie, K_mem_0=km0, V_mem_0=vm0, valid_blk=valid_blk,
        torus_theta=torus_theta, g_roots=g_roots_p, w_xattn_q=wxq, w_xattn_k=wxk, w_xattn_v=wxv,
        gamma_attn=gam, theta_q=tq,
        anchor_bank=anchor_bank, P_km=P_km, phi_mat=phi_mat, psi_mat=psi_mat,
        a_raw_override=a_1,
        init_state=(el0, mu0, lam0, vp0, jp0, st0),
        gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, temp_r=temp_r, ckpt_stride=16,
        K_anchor=km0, rho_persist=1.0,
    )
    mats_5d = _materialize_5d_for_v136({
        "v_seq": v_seq, "aw": aw, "pi_m": pi_m, "alpha": alpha, "phi_mix": phi_mix, "psi_mix": psi_mix,
        "anchor_bank": anchor_bank, "P_km": P_km, "phi_mat": phi_mat, "psi_mat": psi_mat,
    })
    out_snap = persistent_cabinet_snap_autograd(
        v_seq=v_seq, v0_seq=v0_seq, alpha=alpha, erase_logit=erase_logit, p_anc=mats_5d["p_anc"],
        route_st=route_lie, valid_blk=valid_blk, torus_theta=torus_theta, g_roots=g_roots_p,
        w_xattn_q=wxq, w_xattn_k=wxk, w_xattn_v=wxv, gamma_attn=gam, theta_q=tq,
        eta_crys=None, c_cb=c_cb, p_cb=mats_5d["p_cb"], phi=mats_5d["phi"], psi=mats_5d["psi"], beta=a_1.unsqueeze(-1),
        init_state=(el0, lam0_slots, gb0, vp0, jp0, dp0, lam0, st0),
        use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True, use_congruent_decay=True,
        use_cayley_schur=True, use_josephson_snap=False, use_bilinear_coupling=True,
        control_mode=False, n_iters=1,
        gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
    )

    ws = [torch.randn(a.shape, device=dev, generator=gen) * 0.2 for a in (
        out_137[0], out_137[9], out_137[10], out_137[11], out_137[12]
    )]
    shared_inps = [
        v_seq, v0_seq, erase_logit, aw, pi_m, phi_mix, psi_mix,
        torus_theta, g_roots_p, wxq, wxk, wxv, gam, tq,
        c_cb, anchor_bank, P_km, phi_mat, psi_mat, vp0, jp0, mu0, lam0,
    ]
    shared_nms = [
        "v_seq", "v0_seq", "erase_logit", "aw", "pi_m", "phi_mix", "psi_mix",
        "torus_theta", "g_roots", "wxq", "wxk", "wxv", "gamma_attn", "theta_q",
        "c_cb", "anchor_bank", "P_km", "phi_mat", "psi_mat", "vp0", "jp0", "mu0", "lam0",
    ]
    l_137 = sum((a * w).sum() for a, w in zip((out_137[0], out_137[9], out_137[10], out_137[11], out_137[12]), ws))
    l_fp64 = sum((a * w).sum() for a, w in zip((out_fp64[0], out_fp64[9], out_fp64[10], out_fp64[11], out_fp64[12]), ws))
    l_snap = sum((a * w).sum() for a, w in zip((out_snap[0], out_snap[4][:, :, 0], out_snap[5][:, :, 0], out_snap[7], out_snap[8]), ws))

    g_137 = torch.autograd.grad(l_137, shared_inps)
    g_fp64 = torch.autograd.grad(l_fp64, shared_inps)
    g_snap = torch.autograd.grad(l_snap, shared_inps)

    def _summarize(name_a: str, t_a: tuple[torch.Tensor, ...], g_a: tuple[torch.Tensor, ...], t_ref: tuple[torch.Tensor, ...], g_ref: tuple[torch.Tensor, ...]) -> dict[str, Any]:
        fwd_diffs = [float(torch.amax((a - b_t).abs()).item()) for a, b_t in zip(t_a, t_ref)]
        lam_denom = torch.where(t_ref[2].abs() > 1.0, t_ref[2].abs(), torch.ones_like(t_ref[2]))
        lam_rel = float(torch.amax(((t_a[2] - t_ref[2]).abs() / lam_denom)).item())
        named_params = list(zip(shared_nms, shared_inps))
        g_sum = _compare_grads(named_params, g_ref, g_a)
        return {
            "label": name_a,
            "v_hat_seq_abs": fwd_diffs[0],
            "mu_T_abs": fwd_diffs[1],
            "Lambda_T_rel": lam_rel,
            "v_prev_T_abs": fwd_diffs[3],
            "jac_prev_T_abs": fwd_diffs[4],
            "max_fwd_diff": sorted(fwd_diffs)[-1],
            **g_sum,
        }

    t_137 = (out_137[0], out_137[9], out_137[10], out_137[11], out_137[12])
    t_fp64 = (out_fp64[0], out_fp64[9], out_fp64[10], out_fp64[11], out_fp64[12])
    t_snap = (out_snap[0], out_snap[4][:, :, 0], out_snap[5][:, :, 0], out_snap[7], out_snap[8])

    return {
        "fused_node0_vs_fp64": _summarize("v137_node0_vs_fp64", t_137, g_137, t_fp64, g_fp64),
        "j2_snap_vs_fp64": _summarize("j2_snap_vs_fp64", t_snap, g_snap, t_fp64, g_fp64),
        "fused_node0_vs_j2_snap": _summarize("v137_node0_vs_j2_snap", t_137, g_137, t_snap, g_snap),
    }


def _forward_layer_ablated(
    layer: IMMDualSpeedSingleKernelLayerV137_1,
    h_blk: torch.Tensor,
    valid_blk: torch.Tensor,
    use_fused_dual: bool,
    use_fused_u_gemm: bool,
    use_fused_cab_kernel: bool,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Run one layer with independent toggles for (encode_dual, 135-way u_seq GEMM, 4-bank cabinet_v137 kernel)."""
    if use_fused_dual:
        v_seq, u_seq, _ = layer.encode_dual(h_blk, valid_blk)
    else:
        v_seq, u_seq, _ = layer._encode_dual_unfused(h_blk, valid_blk)
    layer._last_v_seq = v_seq
    layer._last_u_seq = u_seq
    layer._last_valid_blk = valid_blk

    base_ops, g_roots, phi_mat, psi_mat = layer._get_stationary_tensors()

    if use_fused_u_gemm:
        w_cat, b_cat = layer._get_fused_u_proj_params()
        u_proj = torch.matmul(u_seq, w_cat.transpose(-1, -2).unsqueeze(0)) + b_cat.view(1, layer.h_cab, 1, -1)
        (
            p_base, p_gate, erase_logit, p_anchor, p_route, p_cluster,
            p_phi_mix, p_psi_mix, p_vip, p_turn, p_wk, p_wq,
            z_slot_raw, z_read, p_gamma, u_slot,
        ) = u_proj.split(layer._u_proj_splits, dim=-1)
    else:
        p_base = layer.w_base(u_seq)
        p_gate = layer.w_gate(u_seq)
        erase_logit = layer.w_erase(u_seq)
        p_anchor = layer.w_anchor(u_seq)
        p_route = layer.w_route(u_seq)
        p_cluster = layer.w_cluster(u_seq)
        p_phi_mix = layer.w_phi_mix(u_seq)
        p_psi_mix = layer.w_psi_mix(u_seq)
        p_vip = layer.kv_w_vip(u_seq)
        p_turn = layer.kv_w_turn(u_seq)
        p_wk = layer.kv_wk(u_seq)
        p_wq = layer.kv_wq(u_seq)
        z_slot_raw = layer.kv_wz(u_seq)
        z_read = layer.kv_wz_read(u_seq)
        p_gamma = layer.kv_w_gamma(u_seq)
        u_slot = layer.kv_w_u(u_seq)

    bw = torch.softmax(p_base, dim=-1)
    v0_seq = layer._compute_v0_seq(v_seq, bw, base_ops)
    alpha = torch.sigmoid(p_gate)
    aw = torch.softmax(p_anchor, dim=-1)
    route_lie = torch.softmax(p_route, dim=-1)
    pi_m = torch.softmax(p_cluster, dim=-1)
    c_cb = torch.matmul(pi_m, layer.C_m.unsqueeze(0))
    phi_mix = torch.softmax(p_phi_mix, dim=-1)
    psi_mix = torch.softmax(p_psi_mix, dim=-1)

    z_patron = layer.compute_patron_logit(h_blk)
    z_vip = p_vip.squeeze(-1)
    z_turn = p_turn.squeeze(-1)
    layer._last_z_vip = z_vip
    layer._last_z_turn = z_turn

    k_t = F.normalize(p_wk, p=2, dim=-1, eps=1e-6)
    q_t = F.normalize(p_wq, p=2, dim=-1, eps=1e-6)
    if use_fused_u_gemm:
        v_t = torch.matmul(v_seq, layer.kv_wv.weight.transpose(-1, -2).unsqueeze(0))
        if layer.kv_wv.bias is not None:
            v_t = v_t + layer.kv_wv.bias.view(1, layer.h_cab, 1, layer.d_val)
    else:
        v_t = layer.kv_wv(v_seq)
    z_slot = _smooth_bounded_z_slot(z_slot_raw)
    gamma_t = _alg_gate(p_gamma.squeeze(-1))
    layer._last_gamma_t = gamma_t
    layer._last_k_t = k_t
    layer._last_route_lie = route_lie

    phi_0, occ_0, k_mem_0, v_mem_0, cab_init = layer._unpack_init_state(None)

    if use_fused_cab_kernel:
        out_cab = persistent_cabinet_v137_1_autograd(
            v_seq=v_seq, v0_seq=v0_seq, erase_logit=erase_logit, aw=aw,
            c_cb=c_cb, pi_m=pi_m, alpha=alpha, phi_mix=phi_mix, psi_mix=psi_mix, route_lie=route_lie,
            z_patron=z_patron, z_vip=z_vip, z_turn=z_turn,
            theta_C=layer.theta_C, theta_kappa=layer.theta_kappa, theta_vip=layer.theta_vip,
            eta_vip=layer.eta_vip, b_bar=layer.b_bar, b_open=layer.b_open,
            k_t=k_t, q_t=q_t, v_t=v_t, z_slot=z_slot, z_read=z_read,
            theta_rho=layer.theta_rho, kappa_ptr=layer.kappa_ptr, gamma_t=gamma_t, u_slot=u_slot,
            W_kv2lie=layer.W_kv2lie, K_mem_0=k_mem_0, V_mem_0=v_mem_0, valid_blk=valid_blk,
            torus_theta=layer.torus_theta, g_roots=g_roots, w_xattn_q=layer.w_xattn_q,
            w_xattn_k=layer.w_xattn_k, w_xattn_v=layer.w_xattn_v, gamma_attn=layer.gamma_attn,
            theta_q=layer.theta_q, anchor_bank=layer.anchor_bank, P_km=layer.P_km,
            phi_mat=phi_mat, psi_mat=psi_mat, phi_0=phi_0, occ_0=occ_0, init_state=cab_init,
            gamma_prior=layer.gamma_prior, lambda_eq=layer.lambda_eq, damping=layer.damping,
            temp_r=layer.temp_r, ckpt_stride=int(layer.ckpt_stride),
            K_anchor=layer.K_anchor, rho_persist=layer.rho_persist,
        )
    else:
        p_anc = torch.einsum("bhtr,hrkd->bhtkd", aw, layer.anchor_bank)
        p_cb = torch.einsum("bhtm,hmkd->bhtkd", pi_m, layer.P_km)
        phi = torch.diag_embed(alpha) + torch.einsum("bhtr,hrkl->bhtkl", phi_mix, phi_mat)
        psi = torch.einsum("bhtr,hrkl->bhtkl", psi_mix, psi_mat)
        out_cab = persistent_cabinet_v136_autograd(
            v_seq=v_seq, v0_seq=v0_seq, erase_logit=erase_logit, p_anc=p_anc,
            c_cb=c_cb, p_cb=p_cb, phi=phi, psi=psi, route_lie=route_lie,
            z_patron=z_patron, z_vip=z_vip, z_turn=z_turn,
            theta_C=layer.theta_C, theta_kappa=layer.theta_kappa, theta_vip=layer.theta_vip,
            eta_vip=layer.eta_vip, b_bar=layer.b_bar, b_open=layer.b_open,
            k_t=k_t, q_t=q_t, v_t=v_t, z_slot=z_slot, z_read=z_read,
            theta_rho=layer.theta_rho, kappa_ptr=layer.kappa_ptr, gamma_t=gamma_t, u_slot=u_slot,
            W_kv2lie=layer.W_kv2lie, K_mem_0=k_mem_0, V_mem_0=v_mem_0, valid_blk=valid_blk,
            torus_theta=layer.torus_theta, g_roots=g_roots, w_xattn_q=layer.w_xattn_q,
            w_xattn_k=layer.w_xattn_k, w_xattn_v=layer.w_xattn_v, gamma_attn=layer.gamma_attn,
            theta_q=layer.theta_q, phi_0=phi_0, occ_0=occ_0, init_state=cab_init,
            gamma_prior=layer.gamma_prior, lambda_eq=layer.lambda_eq, damping=layer.damping,
            temp_r=layer.temp_r, ckpt_stride=int(layer.ckpt_stride),
            K_anchor=layer.K_anchor, rho_persist=layer.rho_persist,
        )
    return layer._finalize_layer_outputs(h_blk, valid_blk, out_cab)


def _forward_model_ablated(
    mod: IMMDualSpeedV137_1Model,
    inp: torch.Tensor,
    tgt: torch.Tensor,
    aux_w_l0: float,
    aux_w_l1: float,
    use_fused_dual: bool,
    use_fused_u_gemm: bool,
    use_fused_cab_kernel: bool,
) -> tuple[torch.Tensor, tuple[torch.Tensor | None, ...]]:
    mod.train()
    h_blk, valid_blk, _ = mod.encode_blocks(inp)
    a_tot = h_blk.new_zeros(())
    h_cur = h_blk
    for lyr in mod.layers:
        assert isinstance(lyr, IMMDualSpeedSingleKernelLayerV137_1)
        h_cur, _ = _forward_layer_ablated(
            lyr, h_cur, valid_blk, use_fused_dual, use_fused_u_gemm, use_fused_cab_kernel
        )
        a_tot = a_tot + lyr._last_a_mean
    mod._last_a_mean = a_tot / float(mod.l_cab)
    mod._last_a_t = mod.layers[-1]._last_a_t
    mod._last_lam_T = mod.layers[-1]._last_lam_T
    assert mod.bb_head is not None
    lg = mod.bb_head(mod.ln_out(h_cur[:, -1]))
    loss = (
        F.cross_entropy(lg, tgt)
        + compute_aux_mse_v137_1(mod, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
        + compute_beta_sparsity_loss_v137_1(mod)
    )
    p_list = [p for _, p in mod.named_parameters() if p.requires_grad]
    gr = torch.autograd.grad(loss, p_list, allow_unused=True)
    return lg.detach(), gr


def _fp64_full_model_attribution(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Compare Unfused FP32 (v1.36) and Fused Node 0 FP32 (v1.37) vs exact IEEE FP64 ground truth at B=2, T_blk=32."""
    bs = int(gates.get("block_size", 16))
    aux_w_l0 = float(gates.get("aux_mse_weight_L0", 0.15))
    aux_w_l1 = float(gates.get("aux_mse_weight_L1", 0.0))
    inp = torch.randint(4, 2000, (2, 32 * bs), device=dev, dtype=torch.int64)
    tgt = torch.randint(0, 6, (2,), device=dev, dtype=torch.int64)

    out: dict[str, Any] = {}
    for tier_n in ("S_250k", "M_1M", "L_4M", "XL_10M"):
        mod = build_v137_1_model("IMM-DualSpeed", tier_n, gates, device=dev, task="babilong", block_size_override=bs)
        assert isinstance(mod, IMMDualSpeedV137_1Model)
        mod.train()

        # Exact FP64 ground truth on identical initial weights
        mod64 = copy.deepcopy(mod).double()
        mod64.train()
        for lyr in mod64.layers:
            lyr.use_fused_preproj_and_4bank = False
        lg64 = mod64.forward_babilong(inp, eager_reference=True, compute_lm_loss=False)
        loss64 = (
            F.cross_entropy(lg64, tgt)
            + compute_aux_mse_v137_1(mod64, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
            + compute_beta_sparsity_loss_v137_1(mod64)
        )
        p64 = [p for _, p in mod64.named_parameters() if p.requires_grad]
        gr64 = torch.autograd.grad(loss64, p64, allow_unused=True)

        train_params = [(nm, p) for nm, p in mod.named_parameters() if p.requires_grad]
        p32 = [p for _, p in train_params]

        for lyr in mod.layers:
            lyr.use_fused_preproj_and_4bank = False
        lg_u = mod.forward_babilong(inp, eager_reference=False, compute_lm_loss=False)
        loss_u = (
            F.cross_entropy(lg_u, tgt)
            + compute_aux_mse_v137_1(mod, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
            + compute_beta_sparsity_loss_v137_1(mod)
        )
        gr_u = torch.autograd.grad(loss_u, p32, allow_unused=True)

        for lyr in mod.layers:
            lyr.use_fused_preproj_and_4bank = True
        lg_f = mod.forward_babilong(inp, eager_reference=False, compute_lm_loss=False)
        loss_f = (
            F.cross_entropy(lg_f, tgt)
            + compute_aux_mse_v137_1(mod, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
            + compute_beta_sparsity_loss_v137_1(mod)
        )
        gr_f = torch.autograd.grad(loss_f, p32, allow_unused=True)

        u_vs_64 = _compare_grads(train_params, gr64, gr_u)
        f_vs_64 = _compare_grads(train_params, gr64, gr_f)
        f_vs_u = _compare_grads(train_params, gr_u, gr_f)

        u_rel = u_vs_64["max_rel_grad_err"]
        f_rel = f_vs_64["max_rel_grad_err"]
        ratio = float(f_rel / u_rel) if u_rel > 0.0 else 1.0

        out[tier_n] = {
            "unfused_vs_fp64": {
                "max_fwd_diff": float((lg_u.double() - lg64).abs().amax().item()),
                **u_vs_64,
            },
            "fused_vs_fp64": {
                "max_fwd_diff": float((lg_f.double() - lg64).abs().amax().item()),
                **f_vs_64,
            },
            "fused_vs_unfused": {
                "max_fwd_diff": float((lg_f - lg_u).abs().amax().item()),
                **f_vs_u,
            },
            "fused_fp64_grad_ratio_vs_unfused": ratio,
        }
        del mod, mod64, lg64, gr64, lg_u, gr_u, lg_f, gr_f
        torch.cuda.empty_cache()
    del inp, tgt
    torch.cuda.empty_cache()
    return out


def _three_way_isolation_t512_b64(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Isolate (a) encode_dual, (b) 135-way u_seq GEMM, (c) cabinet_v137 kernel on M_1M, L_4M, XL_10M at B=64, T_tok=512."""
    bs = int(gates.get("block_size", 16))
    aux_w_l0 = float(gates.get("aux_mse_weight_L0", 0.15))
    aux_w_l1 = float(gates.get("aux_mse_weight_L1", 0.0))
    inp = torch.randint(4, 2000, (64, 512), device=dev, dtype=torch.int64)
    tgt = torch.randint(0, 6, (64,), device=dev, dtype=torch.int64)

    out: dict[str, Any] = {}
    for tier_n in ("M_1M", "L_4M", "XL_10M"):
        mod = build_v137_1_model("IMM-DualSpeed", tier_n, gates, device=dev, task="babilong", block_size_override=bs)
        assert isinstance(mod, IMMDualSpeedV137_1Model)
        train_params = [(nm, p) for nm, p in mod.named_parameters() if p.requires_grad]

        lg_ref, gr_ref = _forward_model_ablated(mod, inp, tgt, aux_w_l0, aux_w_l1, False, False, False)
        tier_res: dict[str, Any] = {}
        for label, d_f, g_f, c_f in (
            ("a_encode_dual_only", True, False, False),
            ("b_gemm135_only", False, True, False),
            ("c_cabinet_v137_only", False, False, True),
            ("abc_all_fused", True, True, True),
        ):
            lg_got, gr_got = _forward_model_ablated(mod, inp, tgt, aux_w_l0, aux_w_l1, d_f, g_f, c_f)
            cmp_res = _compare_grads(train_params, gr_ref, gr_got)
            tier_res[label] = {
                "max_fwd_diff_vs_unfused": float((lg_got - lg_ref).abs().amax().item()),
                **cmp_res,
            }
            del lg_got, gr_got
        out[tier_n] = tier_res
        del mod, lg_ref, gr_ref
        torch.cuda.empty_cache()

    del inp, tgt
    torch.cuda.empty_cache()
    return out


def run_attribution(device_str: str = "cuda:0", out_path: Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    configure_determinism(209)
    dev = set_device(device_str)
    gates = load_gates()

    p1b = _probe1b_fp64_attribution(gates, dev)
    fp64_model = _fp64_full_model_attribution(gates, dev)
    iso = _three_way_isolation_t512_b64(gates, dev)

    res = {
        "schema": "imm_v1_37_1_node0_attribution_v1",
        "signed_by_model": _MODEL_SIGNATURE,
        "device": torch.cuda.get_device_name(dev),
        "probe1b_attribution": p1b,
        "full_model_b2_t32_vs_fp64": fp64_model,
        "three_way_isolation_b64_t512": iso,
        "wall_clock_s": float(time.perf_counter() - t0),
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Node 0 Parity Attribution & FP64 Ground Truth Probe")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", default="public/data/v1_37_1_scaling/node0_attribution.json")
    args = p.parse_args()
    res = run_attribution(args.device, Path(args.out))
    print(f"[attr] p1b_137_vs_fp64={res['probe1b_attribution']['fused_node0_vs_fp64']['max_rel_grad_err']:.2e} ({res['probe1b_attribution']['fused_node0_vs_fp64']['worst_grad_param']})")
    for t_n, r in res["three_way_isolation_b64_t512"].items():
        print(
            f"[{t_n}] dual={r['a_encode_dual_only']['max_rel_grad_err']:.2e} "
            f"gemm135={r['b_gemm135_only']['max_rel_grad_err']:.2e} "
            f"cab137={r['c_cabinet_v137_only']['max_rel_grad_err']:.2e} "
            f"all={r['abc_all_fused']['max_rel_grad_err']:.2e} "
            f"({r['abc_all_fused']['worst_grad_param']})"
        )


if __name__ == "__main__":
    main()
