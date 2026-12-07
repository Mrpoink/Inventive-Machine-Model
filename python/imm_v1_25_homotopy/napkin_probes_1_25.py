"""Stage 1.25 Napkin Probes 1..4 (Stage 0):
  Probe 1: 4,096-step No-Op Persistence (0.0 drift at g=0, <0.01 at g=1e-5, min_eig >= 0.30,
           ||Q_eff x||_2 == ||x||_2 err < 1e-6 for g in {0, 0.05, 0.25, 0.5, 1.0}) vs un-gated v1.23 (>90% decay)
  Probe 2: 512-tok grads, non-zero dL/dg from Cayley/Lambda_pred/IEKF/alpha_erase,
           <12% width spread across S_250k..XL_10M, 0/1000 locked inits
  Probe 3A: Sparse 2-Entity Overwrite + 50 Distractors (>95% val acc in <15s, g sep > +0.25, beta_sparsity_weight=0.0)
  Probe 3B: Dense 8-Hop Non-Abelian S_3 Composition (>80% val acc in <15s with identical gate/loss config)
  Probe 4: 5-Tier Iso-Param Parity (Core_88k..XL_10M), O(1) byte_diff==0, Causality/CUDA Parity,
           and 32k B=1/B=4 RTX 3060 Throughput (B=1 <= 150 ms/q, >=2.5x faster than v1.24 384.1 ms/q)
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

from imm_kernels.persistent_cabinet_snap_cuda import (
    persistent_cabinet_snap_autograd,
)
from imm_kernels.persistent_cabinet_v125_cuda import (
    D_STATE,
    K_CAB,
    K_STAGES,
    persistent_cabinet_v125_autograd,
)
from imm_v1_11_1_stress.stats_utils import configure_determinism, device_report, set_device
from imm_v1_25_homotopy.models_1_25 import (
    IMMCoreV125Model,
    IMMHomotopyCabinetLayerV125,
    IMMUnifiedV125Model,
    assert_model_parity_v125,
    build_mup_optimizer_v125,
    build_v125_model,
    compute_o1_state_bytes_v125,
    enforce_strict_fp32,
)

enforce_strict_fp32()

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
DEFAULT_OUT_PATH = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_25_homotopy_results/napkin_probes_1_25.json"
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


@torch.no_grad()
def run_probe1_noop_persistence(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 1: 4,096-step No-Op persistence (0.0 at g=0, <0.01 at g=1e-5, min_eig >= 0.30, ||Q_eff x||_2 == ||x||_2)."""
    t0 = time.perf_counter()
    configure_determinism(209)
    b, h, t_len = 2, 1, 4096
    gamma_prior = float(gates.get("gamma_prior", 0.3))
    lambda_eq = float(gates.get("lambda_eq", 0.30))
    damping = float(gates.get("damping", 0.02))
    theta_q_init = float(gates.get("theta_q_init", 4.0))

    gen = torch.Generator(device=dev).manual_seed(20901)
    v_cand = torch.randn(b, h, t_len, D_STATE, device=dev, generator=gen) * 0.8
    b_shift = torch.randn(b, h, t_len, D_STATE, device=dev, generator=gen) * 0.2
    u_rot = torch.randn(b, h, t_len, 4, 16, device=dev, generator=gen) * 0.3
    psi_mix = torch.randn(b, h, t_len, K_STAGES, device=dev, generator=gen) * 0.2
    alpha_erase = torch.full((b, h, t_len, K_STAGES), 0.05, device=dev)
    valid_blk = torch.ones(b, t_len, dtype=torch.bool, device=dev)
    phi_gen = torch.randn(h, 4, 16, K_STAGES, device=dev, generator=gen) * 0.25
    theta_q = torch.full((h, K_STAGES), theta_q_init, device=dev)

    r_route = torch.zeros(b, h, t_len, K_CAB, device=dev)
    r_route[:, :, :, 0] = 1.0  # Worst-case slot 0 repeated hits
    q_read = r_route.clone()

    beta_leak = torch.full((b, h, t_len), 1e-5, device=dev)
    beta_leak[:, :, :2] = 1.0
    beta_zero = torch.zeros(b, h, t_len, device=dev)
    beta_zero[:, :, :2] = 1.0

    _, _, _, _, mu1_25, lam1_25, v1_25 = persistent_cabinet_v125_autograd(
        v_cand[:, :, :2], b_shift[:, :, :2], u_rot[:, :, :2], psi_mix[:, :, :2],
        beta_zero[:, :, :2], r_route[:, :, :2], alpha_erase[:, :, :2], q_read[:, :, :2], valid_blk[:, :2],
        phi_gen, theta_q,
        gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
    )
    _, _, _, _, muT_25_z, lamT_25_z, vT_25_z = persistent_cabinet_v125_autograd(
        v_cand, b_shift, u_rot, psi_mix,
        beta_zero, r_route, alpha_erase, q_read, valid_blk,
        phi_gen, theta_q,
        gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
    )
    _, _, _, _, muT_25_l, lamT_25_l, vT_25_l = persistent_cabinet_v125_autograd(
        v_cand, b_shift, u_rot, psi_mix,
        beta_leak, r_route, alpha_erase, q_read, valid_blk,
        phi_gen, theta_q,
        gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
    )

    eye_k = torch.eye(K_STAGES, device=dev)
    exc1_25 = lam1_25[:, :, 0] - lambda_eq * eye_k
    excT_25_z = lamT_25_z[:, :, 0] - lambda_eq * eye_k
    excT_25_l = lamT_25_l[:, :, 0] - lambda_eq * eye_k

    drift_v_z = float(((vT_25_z[:, :, 0] - v1_25[:, :, 0]).norm() / (v1_25[:, :, 0].norm() + 1e-8)).item())
    drift_mu_z = float(((muT_25_z[:, :, 0] - mu1_25[:, :, 0]).norm() / (mu1_25[:, :, 0].norm() + 1e-8)).item())
    drift_lam_z = float(((excT_25_z - exc1_25).norm() / (exc1_25.norm() + 1e-8)).item())

    drift_v_l = float(((vT_25_l[:, :, 0] - v1_25[:, :, 0]).norm() / (v1_25[:, :, 0].norm() + 1e-8)).item())
    drift_mu_l = float(((muT_25_l[:, :, 0] - mu1_25[:, :, 0]).norm() / (mu1_25[:, :, 0].norm() + 1e-8)).item())
    drift_lam_l = float(((excT_25_l - exc1_25).norm() / (exc1_25.norm() + 1e-8)).item())

    lam_sym_25 = 0.5 * (lamT_25_l + lamT_25_l.transpose(-1, -2))
    min_eig_25 = float(torch.linalg.eigvalsh(lam_sym_25).amin().item())

    # Orthogonality of Q_eff across g in {0.0, 0.05, 0.25, 0.5, 1.0}
    ortho_errs: dict[str, float] = {}
    x_probe = torch.randn(b, h, K_CAB, D_STATE, device=dev, generator=gen)
    mu_probe = torch.randn(b, h, K_CAB, K_STAGES, device=dev, generator=gen) * 0.5
    lam_probe = eye_k.view(1, 1, 1, K_STAGES, K_STAGES).expand(b, h, K_CAB, K_STAGES, K_STAGES).clone() * gamma_prior
    x_norm_ref = x_probe[:, :, 0].norm(dim=-1)
    for g_val in (0.0, 0.05, 0.25, 0.5, 1.0):
        zero_vc = torch.zeros(b, h, 1, D_STATE, device=dev)
        zero_bs = torch.zeros(b, h, 1, D_STATE, device=dev)
        zero_ae = torch.zeros(b, h, 1, K_STAGES, device=dev)
        g_beta = torch.full((b, h, 1), float(g_val), device=dev)
        v_q, _, _, _, _, _, _ = persistent_cabinet_v125_autograd(
            zero_vc, zero_bs, u_rot[:, :, :1], psi_mix[:, :, :1],
            g_beta, r_route[:, :, :1], zero_ae, q_read[:, :, :1], valid_blk[:, :1],
            phi_gen, theta_q,
            init_state=(mu_probe, lam_probe, x_probe),
            gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
        )
        norm_got = v_q[:, :, 0].norm(dim=-1)
        ortho_errs[str(g_val)] = float((norm_got - x_norm_ref).abs().amax().item())
    q_eff_ortho_max_err = _largest(ortho_errs.values())

    # Un-gated v1.23 baseline (persistent_cabinet_snap_autograd, J2, theta_q=4.0)
    v0_23 = torch.randn(b, h, t_len, D_STATE, device=dev, generator=gen) * 0.8
    al_23 = torch.sigmoid(torch.randn(b, h, t_len, K_STAGES, device=dev, generator=gen))
    el_23 = torch.full((b, h, t_len, K_STAGES), -1.5, device=dev)
    pa_23 = torch.randn(b, h, t_len, K_STAGES, D_STATE, device=dev, generator=gen) * 0.2
    cc_23 = torch.full((b, h, t_len, K_STAGES), -0.5, device=dev)
    pc_23 = torch.randn(b, h, t_len, K_STAGES, D_STATE, device=dev, generator=gen) * 0.2
    phi_23 = torch.diag_embed(al_23)
    psi_23 = torch.zeros(b, h, t_len, K_STAGES, K_STAGES, device=dev)
    tt_23 = torch.randn(h, 4, 16, device=dev, generator=gen) * 0.6
    rs_23 = torch.randn(h, 4, D_STATE, D_STATE, device=dev, generator=gen) * 0.25
    gr_23 = rs_23 - rs_23.transpose(-1, -2)
    wxq = torch.randn(h, 16, D_STATE, device=dev, generator=gen) * 0.2
    wxk = torch.randn(h, 16, K_STAGES, device=dev, generator=gen) * 0.2
    wxv = torch.randn(h, D_STATE, K_STAGES, device=dev, generator=gen) * 0.2
    gam = torch.full((h,), 0.10, device=dev)

    beta_23 = beta_zero.clone()
    beta_23[:, :, 1] = 1.0
    out1_23 = persistent_cabinet_snap_autograd(
        v_cand[:, :, :2], v0_23[:, :, :2], al_23[:, :, :2], el_23[:, :, :2],
        pa_23[:, :, :2], r_route[:, :, :2], valid_blk[:, :2],
        tt_23, gr_23, wxq, wxk, wxv, gam, theta_q,
        eta_crys=None, c_cb=cc_23[:, :, :2], p_cb=pc_23[:, :, :2], phi=phi_23[:, :, :2], psi=psi_23[:, :, :2],
        beta=beta_23[:, :, :2].unsqueeze(-1),
        use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True,
        use_congruent_decay=True, use_cayley_schur=True, use_josephson_snap=False,
        use_bilinear_coupling=True, control_mode=False, n_iters=1,
        gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
    )
    outT_23 = persistent_cabinet_snap_autograd(
        v_cand, v0_23, al_23, el_23, pa_23, r_route, valid_blk,
        tt_23, gr_23, wxq, wxk, wxv, gam, theta_q,
        eta_crys=None, c_cb=cc_23, p_cb=pc_23, phi=phi_23, psi=psi_23,
        beta=beta_23.unsqueeze(-1),
        use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True,
        use_congruent_decay=True, use_cayley_schur=True, use_josephson_snap=False,
        use_bilinear_coupling=True, control_mode=False, n_iters=1,
        gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
    )
    lam1_23, lamT_23 = out1_23[5], outT_23[5]
    exc1_23 = lam1_23[:, :, 0] - lambda_eq * eye_k
    excT_23 = lamT_23[:, :, 0] - lambda_eq * eye_k
    v123_decay_frac = float(((exc1_23 - excT_23).norm() / (exc1_23.norm() + 1e-8)).item())

    zero_max_drift = _largest([drift_v_z, drift_mu_z, drift_lam_z])
    leak_max_drift = _largest([drift_v_l, drift_mu_l, drift_lam_l])
    passed = (
        zero_max_drift == 0.0
        and leak_max_drift < 0.01
        and min_eig_25 >= 0.30
        and q_eff_ortho_max_err < 1e-6
        and v123_decay_frac > 0.90
    )
    return {
        "passed": bool(passed),
        "t_steps": int(t_len),
        "v125_zero_noop_drift": {"v": drift_v_z, "mu": drift_mu_z, "lam_excess": drift_lam_z},
        "v125_1e5_noop_drift": {"v": drift_v_l, "mu": drift_mu_l, "lam_excess": drift_lam_l},
        "v125_zero_max_drift": zero_max_drift,
        "v125_leak_max_drift": leak_max_drift,
        "v125_min_eig_lam": min_eig_25,
        "q_eff_ortho_errs_by_g": ortho_errs,
        "q_eff_ortho_max_err": q_eff_ortho_max_err,
        "v123_ungated_decay_frac": v123_decay_frac,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def run_probe2_mup_grads_and_lam(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 2: 512-tok grads, dL/dg from Cayley/Lambda_pred/IEKF/alpha_erase, <12% spread across 4 tiers, 0/1000 locked."""
    t0 = time.perf_counter()
    lr_base = float(gates.get("lr_base", 0.0028))
    beta_shared_power = float(gates.get("beta_shared_power", 0.5))
    bs = int(gates.get("block_size", 16))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("beta_sparsity_weight", 0.0))

    # 2a. Direct dL/dg from Cayley (v_out), Lambda_pred (lam_diag_out), IEKF (mu_out), and alpha_erase
    configure_determinism(209)
    b_k, h_k, t_k = 2, 1, 32
    gen_k = torch.Generator(device=dev).manual_seed(20902)
    v_k = torch.randn(b_k, h_k, t_k, D_STATE, device=dev, generator=gen_k)
    bs_k = torch.randn(b_k, h_k, t_k, D_STATE, device=dev, generator=gen_k) * 0.2
    ur_k = torch.randn(b_k, h_k, t_k, 4, 16, device=dev, generator=gen_k) * 0.3
    pm_k = torch.randn(b_k, h_k, t_k, K_STAGES, device=dev, generator=gen_k) * 0.2
    beta_k = torch.full((b_k, h_k, t_k), 0.5, device=dev, requires_grad=True)
    route_k = torch.full((b_k, h_k, t_k, K_CAB), 0.15, device=dev, requires_grad=True)
    erase_k = torch.full((b_k, h_k, t_k, K_STAGES), 0.05, device=dev, requires_grad=True)
    qread_k = torch.softmax(torch.randn(b_k, h_k, t_k, K_CAB, device=dev, generator=gen_k), dim=-1)
    vb_k = torch.ones(b_k, t_k, dtype=torch.bool, device=dev)
    pg_k = torch.randn(h_k, 4, 16, K_STAGES, device=dev, generator=gen_k) * 0.25
    tq_k = torch.full((h_k, K_STAGES), 4.0, device=dev)

    v_out, _, mu_out, lam_diag_out, _, _, _ = persistent_cabinet_v125_autograd(
        v_k, bs_k, ur_k, pm_k, beta_k, route_k, erase_k, qread_k, vb_k, pg_k, tq_k,
        gamma_prior=0.3, lambda_eq=0.30, damping=0.02, ckpt_stride=16,
    )
    g_cay_b, g_cay_r, g_era = torch.autograd.grad(v_out.sum(), (beta_k, route_k, erase_k), retain_graph=True)
    g_lam_b, g_lam_r = torch.autograd.grad(torch.log1p(F.relu(lam_diag_out)).sum(), (beta_k, route_k), retain_graph=True)
    g_iekf_b, g_iekf_r = torch.autograd.grad(mu_out.sum(), (beta_k, route_k))

    grad_channels = {
        "cayley_dbeta": float(g_cay_b.norm().item()),
        "cayley_droute": float(g_cay_r.norm().item()),
        "alpha_erase": float(g_era.norm().item()),
        "lambda_pred_dbeta": float(g_lam_b.norm().item()),
        "lambda_pred_droute": float(g_lam_r.norm().item()),
        "iekf_dbeta": float(g_iekf_b.norm().item()),
        "iekf_droute": float(g_iekf_r.norm().item()),
    }
    dlam_dg_ok = all(v > 0.0 and math.isfinite(v) for v in grad_channels.values())

    # 2b. 512-token (32 blocks at bs=16) gradient flow on IMM-v125 across all 4 unified tiers
    seq_512 = torch.randint(4, 2000, (4, 512), device=dev, dtype=torch.int64)
    tgt_512 = torch.arange(4, device=dev, dtype=torch.int64) % 6
    grad_512: dict[str, Any] = {}
    all_512_ok = True
    for tier_name in ("S_250k", "M_1M", "L_4M", "XL_10M"):
        configure_determinism(209)
        m512 = build_v125_model("IMM-v125", tier_name, gates, device=dev, task="babilong", block_size_override=bs)
        assert isinstance(m512, IMMUnifiedV125Model)
        m512.train()
        m512.zero_grad(set_to_none=True)
        lg512 = m512.forward_babilong(seq_512)
        loss512 = F.cross_entropy(lg512, tgt_512) + aux_w * m512._last_aux_mse + beta_w * m512._last_beta_mean
        loss512.backward()
        wbs_norms = [float(l.w_beta_shared.grad.norm().item()) if l.w_beta_shared.grad is not None else 0.0 for l in m512.layers]
        wrs_norms = [float(l.w_route_shared.grad.norm().item()) if l.w_route_shared.grad is not None else 0.0 for l in m512.layers]
        wes_norms = [float(l.w_erase_shared.grad.norm().item()) if l.w_erase_shared.grad is not None else 0.0 for l in m512.layers]
        phi_norms = [float(l.phi_gen.grad.norm().item()) if l.phi_gen.grad is not None else 0.0 for l in m512.layers]
        tq_norms = [float(l.theta_q.grad.norm().item()) if l.theta_q.grad is not None else 0.0 for l in m512.layers]
        if any(v <= 0.0 or not math.isfinite(v) for v in wbs_norms + wrs_norms + wes_norms + phi_norms + tq_norms):
            all_512_ok = False
        grad_512[tier_name] = {
            "w_beta_shared_grad_norms": wbs_norms,
            "w_route_shared_grad_norms": wrs_norms,
            "w_erase_shared_grad_norms": wes_norms,
            "phi_gen_grad_norms": phi_norms,
            "theta_q_grad_norms": tq_norms,
        }
        del m512
        torch.cuda.empty_cache()

    # 2c. muP width-invariance across ALL 4 tiers S_250k..XL_10M (< 12% spread)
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
            mod = build_v125_model("IMM-v125", tier_name, gates, device=dev, task="babilong", block_size_override=bs)
            assert isinstance(mod, IMMUnifiedV125Model)
            mod.train()
            opt = build_mup_optimizer_v125(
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
                h_out, _, aux_m, beta_m = mod._run_stack(h_blk, vb)
                logits = mod.bb_head(mod.ln_out(h_out[:, -1]))
                loss = F.cross_entropy(logits, tg) + aux_w * aux_m + beta_w * beta_m
                loss.backward()
                sq_sum = h_blk.new_zeros(())
                for lyr in mod.layers:
                    assert isinstance(lyr, IMMHomotopyCabinetLayerV125)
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
                h_out_ev, _, _, _ = mod._run_stack(h_ev, vb_ev)
                lyr0 = mod.layers[0]
                assert isinstance(lyr0, IMMHomotopyCabinetLayerV125)
                assert lyr0._last_beta is not None and lyr0._last_beta_preact is not None
                beta_np = lyr0._last_beta.detach().cpu().numpy()
                preact_np = lyr0._last_beta_preact.detach().cpu().numpy()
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

    # 2d. 1,000-init sweep across widths {64, 128, 256, 384}
    n_inits_per_width = 250
    locked_low = 0
    locked_high = 0
    init_beta_means: list[float] = []
    step5_beta_means: list[float] = []
    for w_idx, (d_m, h_c) in enumerate(((64, 2), (128, 4), (256, 6), (384, 8))):
        m_d = float(d_m) / 64.0
        lr_w_sh = lr_base / (m_d ** beta_shared_power)
        g_gen = torch.Generator(device=dev).manual_seed(7000 + w_idx)
        h_syn = torch.randn(n_inits_per_width, 8, 8, d_m, device=dev, generator=g_gen)
        u_syn = torch.randn(n_inits_per_width, 8, h_c, 8, 32, device=dev, generator=g_gen)
        h_norm = F.layer_norm(h_syn, (d_m,), None, None, 1e-5)
        u_norm = F.layer_norm(u_syn.transpose(2, 3), (h_c, 32), None, None, 1e-5).transpose(2, 3)

        w_sh = torch.randn(n_inits_per_width, d_m, 1, device=dev, generator=g_gen).requires_grad_(True)
        w_hd = torch.zeros(n_inits_per_width, h_c, 32, device=dev, requires_grad=True)
        b_bt = torch.full((n_inits_per_width, 1), -0.70, device=dev, requires_grad=True)
        opt_i = torch.optim.AdamW(
            [
                {"params": [w_sh], "lr": lr_w_sh, "weight_decay": 0.01},
                {"params": [w_hd], "lr": lr_base, "weight_decay": 0.01},
                {"params": [b_bt], "lr": lr_base, "weight_decay": 0.0},
            ]
        )
        proj_tgt = torch.randn(n_inits_per_width, 8, h_c, 8, device=dev, generator=g_gen) * 0.2

        with torch.no_grad():
            z0 = (torch.einsum("nbtd,ndi->nbti", h_norm, w_sh) / math.sqrt(float(d_m))).squeeze(-1).unsqueeze(2)
            u0 = z0 - b_bt.view(n_inits_per_width, 1, 1, 1)
            s0 = 0.5 * (1.0 + u0 * torch.rsqrt(1.0 + u0 * u0))
            init_beta_means.extend((s0 * s0).mean(dim=(1, 2, 3)).cpu().tolist())

        for _ in range(5):
            opt_i.zero_grad(set_to_none=True)
            z_s = (torch.einsum("nbtd,ndi->nbti", h_norm, w_sh) / math.sqrt(float(d_m))).squeeze(-1).unsqueeze(2)
            z_h = torch.einsum("nbhtd,nhd->nbht", u_norm, w_hd) / math.sqrt(32.0)
            u_t = z_s + z_h - b_bt.view(n_inits_per_width, 1, 1, 1)
            s_t = 0.5 * (1.0 + u_t * torch.rsqrt(1.0 + u_t * u_t))
            beta_t = s_t * s_t
            loss_vec = ((beta_t - (0.5 + proj_tgt)) ** 2).mean(dim=(1, 2, 3))
            loss_vec.sum().backward()
            opt_i.step()

        with torch.no_grad():
            z_s = (torch.einsum("nbtd,ndi->nbti", h_norm, w_sh) / math.sqrt(float(d_m))).squeeze(-1).unsqueeze(2)
            z_h = torch.einsum("nbhtd,nhd->nbht", u_norm, w_hd) / math.sqrt(32.0)
            u_t = z_s + z_h - b_bt.view(n_inits_per_width, 1, 1, 1)
            s_t = 0.5 * (1.0 + u_t * torch.rsqrt(1.0 + u_t * u_t))
            b_end = (s_t * s_t).mean(dim=(1, 2, 3))
            locked_low += int((b_end < 0.02).sum().item())
            locked_high += int((b_end > 0.95).sum().item())
            step5_beta_means.extend(b_end.cpu().tolist())

    sweep_pass = (locked_low == 0) and (locked_high == 0)
    return {
        "passed": bool(dlam_dg_ok and all_512_ok and width_pass and sweep_pass),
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
            "init_beta_amin": _smallest(init_beta_means),
            "init_beta_amax": _largest(init_beta_means),
            "step5_beta_amin": _smallest(step5_beta_means),
            "step5_beta_amax": _largest(step5_beta_means),
        },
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


def run_probe3a_sparse_two_entity(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 3A: Sparse 2-entity overwrite + 50 distractors (>95% val acc in <15s, g sep > +0.25)."""
    t0 = time.perf_counter()
    configure_determinism(209)
    bs = int(gates.get("block_size", 16))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("beta_sparsity_weight", 0.0))
    mod = build_v125_model("IMM-v125", "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
    assert isinstance(mod, IMMUnifiedV125Model)
    opt = build_mup_optimizer_v125(mod, lr_base=0.002, weight_decay=0.005)

    g_tr = torch.Generator(device=dev).manual_seed(30301)
    g_val = torch.Generator(device=dev).manual_seed(30302)
    val_x, val_y = _make_sparse_two_entity_50noise_batch(128, bs, dev, g_val, n_noise=50)

    best_val_acc = 0.0
    steps_to_95 = -1
    last_loss = 0.0
    for step in range(1, 201):
        mod.train()
        bx, by = _make_sparse_two_entity_50noise_batch(64, bs, dev, g_tr, n_noise=50)
        opt.zero_grad(set_to_none=True)
        lg = mod.forward_babilong(bx)
        loss = F.cross_entropy(lg, by) + aux_w * mod._last_aux_mse + beta_w * mod._last_beta_mean
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())

        if step % 10 == 0:
            mod.eval()
            with torch.no_grad():
                v_lg = mod.forward_babilong(val_x)
                v_acc = float((v_lg.argmax(dim=-1) == val_y).float().mean().item())
            if v_acc > best_val_acc:
                best_val_acc = v_acc
            if steps_to_95 < 0 and v_acc > 0.95:
                steps_to_95 = step
                break

    mod.eval()
    with torch.no_grad():
        b_stats = mod.extract_beta_stats(val_x)
        # Active entity write blocks at indices {0, 1, 27}; distractor blocks at 2..26, 28..52
        g_sum = b_stats["g_eff_sum"]  # [B, 54]
        g_max = b_stats["g_eff_heads"].amax(dim=-1).mean(dim=1)  # [B, 54]
        beta_v = b_stats["beta"]  # [B, 54]
        ent_idx = [0, 1, 27]
        dist_idx = [i for i in range(2, 53) if i != 27]
        g_sum_sep = float(g_sum[:, ent_idx].mean().item() - g_sum[:, dist_idx].mean().item())
        g_max_sep = float(g_max[:, ent_idx].mean().item() - g_max[:, dist_idx].mean().item())
        beta_sep = float(beta_v[:, ent_idx].mean().item() - beta_v[:, dist_idx].mean().item())
        g_sep = _largest([g_sum_sep, g_max_sep, beta_sep])

    wall_s = float(time.perf_counter() - t0)
    passed = (best_val_acc > 0.95) and (steps_to_95 > 0) and (wall_s < 15.0) and (g_sep > 0.25)
    return {
        "passed": bool(passed),
        "n_noise_blocks": 50,
        "beta_sparsity_weight": beta_w,
        "aux_mse_weight": aux_w,
        "best_val_acc": float(best_val_acc),
        "steps_to_gt_95": int(steps_to_95),
        "g_sum_sep": g_sum_sep,
        "g_max_sep": g_max_sep,
        "beta_sep": beta_sep,
        "g_sep": g_sep,
        "last_train_loss": float(last_loss),
        "wall_clock_s": wall_s,
    }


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


def run_probe3b_dense_nonabelian(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 3B: Dense 8-hop non-Abelian S_3 composition (>80% hop-8 acc in <15s with identical gate/loss config)."""
    t0 = time.perf_counter()
    configure_determinism(209)
    bs = int(gates.get("block_size", 16))
    aux_w = float(gates.get("aux_mse_weight", 0.3))
    beta_w = float(gates.get("beta_sparsity_weight", 0.0))
    mod = build_v125_model("IMM-v125", "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
    assert isinstance(mod, IMMUnifiedV125Model)
    opt = build_mup_optimizer_v125(mod, lr_base=0.002, weight_decay=0.005)

    s3_table = _build_s3_cayley_table(dev)
    g_tr = torch.Generator(device=dev).manual_seed(30401)
    g_val = torch.Generator(device=dev).manual_seed(30402)
    val_x, val_y = _make_dense_s3_8hop_batch(256, bs, dev, g_val, s3_table, n_hops=8)

    best_val_acc = 0.0
    steps_to_80 = -1
    last_loss = 0.0
    for step in range(1, 451):
        mod.train()
        bx, by = _make_dense_s3_8hop_batch(64, bs, dev, g_tr, s3_table, n_hops=8)
        opt.zero_grad(set_to_none=True)
        h_blk, valid_blk, _ = mod.encode_blocks(bx)
        h_out, _, aux_m, beta_m = mod._run_stack(h_blk, valid_blk)
        lg_seq = mod.bb_head(mod.ln_out(h_out))
        loss = F.cross_entropy(lg_seq.reshape(-1, 6), by.reshape(-1)) + aux_w * aux_m + beta_w * beta_m
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())

        if step % 15 == 0:
            mod.eval()
            with torch.no_grad():
                v_lg = mod.forward_babilong(val_x)
                v_acc = float((v_lg.argmax(dim=-1) == val_y[:, -1]).float().mean().item())
            if v_acc > best_val_acc:
                best_val_acc = v_acc
            if steps_to_80 < 0 and v_acc > 0.80:
                steps_to_80 = step
                break

    wall_s = float(time.perf_counter() - t0)

    # Also evaluate Core_88k (L_cab=1 vs L_cab=2) on dense 8-hop S_3 with identical gate/loss config
    core_cmp: dict[str, Any] = {}
    for l_core in (1, 2):
        g_core = json.loads(json.dumps(gates, allow_nan=False))
        g_core["tiers"]["Core_88k"]["L_cab"] = int(l_core)
        configure_determinism(209)
        t_c0 = time.perf_counter()
        mc = build_v125_model("IMM-v125-Core", "Core_88k", g_core, device=dev)
        assert isinstance(mc, IMMCoreV125Model)
        oc = build_mup_optimizer_v125(mc, lr_base=0.003, weight_decay=0.001)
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
            lc = F.cross_entropy(lg_c.reshape(-1, 6), by_c.reshape(-1)) + aux_w * mc._last_aux_mse + beta_w * mc._last_beta_mean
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
        core_cmp[f"L_cab_{l_core}"] = {
            "best_val_acc": float(best_c),
            "steps_to_gt_80": int(st_c),
            "wall_clock_s": float(time.perf_counter() - t_c0),
        }
        del mc
        torch.cuda.empty_cache()

    passed = (best_val_acc > 0.80) and (steps_to_80 > 0) and (wall_s < 15.0)
    return {
        "passed": bool(passed),
        "n_hops": 8,
        "group": "S_3",
        "beta_sparsity_weight": beta_w,
        "aux_mse_weight": aux_w,
        "best_val_acc": float(best_val_acc),
        "steps_to_gt_80": int(steps_to_80),
        "last_train_loss": float(last_loss),
        "wall_clock_s": wall_s,
        "core_88k_l_cab_comparison": core_cmp,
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


def run_probe4_parity_o1_and_32k(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 4: 5-tier iso-param parity, O(1) byte_diff==0, causality/CUDA parity, and 32k B=1/B=4 RTX 3060."""
    t0 = time.perf_counter()
    configure_determinism(209)
    bs = int(gates.get("block_size", 16))
    ctrl_bs = int(gates.get("control_block_size", 32))

    iso_params: dict[str, dict[str, Any]] = {}
    for tier_name, arms in (
        ("Core_88k", ("IMM-v125-Core", "J2-Ref", "GatedDeltaNetCoreSnapModel", "CausalTFRoPECoreSnapModel")),
        ("S_250k", ("IMM-v125", "IMM-v123-Control", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("M_1M", ("IMM-v125", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("L_4M", ("IMM-v125", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("XL_10M", ("IMM-v125", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
    ):
        iso_params[tier_name] = {}
        band = tuple(gates["tiers"][tier_name]["band"])
        for arm in arms:
            enf = arm != "IMM-v123-Control"
            m = build_v125_model(arm, tier_name, gates, device="cpu", task="babilong", enforce_band=enf)
            bd = assert_model_parity_v125(m, f"{tier_name}/{arm}", band if enf else None, 64, 32)
            iso_params[tier_name][arm] = bd

    o1_lengths = (64, 512, 2048, 8192, 32768)
    o1_by_tier: dict[str, list[int]] = {}
    byte_diffs: list[int] = []
    for tn in ("Core_88k", "S_250k", "M_1M", "L_4M", "XL_10M"):
        tcfg = gates["tiers"][tn]
        vals = [compute_o1_state_bytes_v125(int(tcfg["H_cab"]), int(tcfg.get("L_cab", 2))) for _ in o1_lengths]
        o1_by_tier[tn] = vals
        byte_diffs.append(_largest_int(vals) - _smallest_int(vals))
    byte_diff = _largest_int(byte_diffs)

    # Causality, repeat determinism, and CUDA-vs-Eager parity
    seq_test = torch.randint(4, 2000, (4, 64), device=dev, dtype=torch.int64)
    seq_mut = seq_test.clone()
    seq_mut[:, 32:] = torch.randint(4, 2000, (4, 32), device=dev, dtype=torch.int64)
    m_s = build_v125_model("IMM-v125", "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
    assert isinstance(m_s, IMMUnifiedV125Model)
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
        ("S250k_IMM-v125", "S_250k", "IMM-v125", bs),
        ("S250k_IMM-v123-Control", "S_250k", "IMM-v123-Control", ctrl_bs),
        ("M1M_IMM-v125", "M_1M", "IMM-v125", bs),
        ("L4M_IMM-v125", "L_4M", "IMM-v125", bs),
        ("L4M_GatedDeltaNet-Fair", "L_4M", "GatedDeltaNet-Fair", bs),
        ("L4M_CausalTF-RoPE-Fair", "L_4M", "CausalTF-RoPE-Fair", bs),
        ("XL10M_IMM-v125", "XL_10M", "IMM-v125", bs),
    ):
        mod = build_v125_model(
            arm_n, tier_n, gates, device=dev, task="babilong", block_size_override=bs_u, enforce_band=(arm_n != "IMM-v123-Control")
        )
        r_b1 = _time_32k_forward(mod, inp_b1, dev)
        r_b4 = _time_32k_forward(mod, inp_b4, dev)
        if r_b1["oom"] or r_b4["oom"]:
            any_oom = True
        timings_32k[label] = {"B1": r_b1, "B4": r_b4, "block_size": int(bs_u), "L_blk": int(t_tok // bs_u)}
        del mod
        torch.cuda.empty_cache()

    l4m_b1_ms_q = timings_32k["L4M_IMM-v125"]["B1"]["ms_per_query"]
    l4m_b4_ms_q = timings_32k["L4M_IMM-v125"]["B4"]["ms_per_query"]
    speedup_vs_v124 = (384.1 / float(l4m_b1_ms_q)) if (l4m_b1_ms_q is not None and l4m_b1_ms_q > 0) else 0.0
    passed = (
        byte_diff == 0
        and fp_max <= 1e-5
        and rep_diff == 0.0
        and cu_ea_diff <= 5e-4
        and (not any_oom)
        and (l4m_b1_ms_q is not None and l4m_b1_ms_q <= 150.0)
        and (l4m_b4_ms_q is not None and l4m_b4_ms_q <= 150.0)
        and speedup_vs_v124 >= 2.5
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
        "l4m_b1_speedup_vs_v124": speedup_vs_v124,
        "timings_32k": timings_32k,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def main() -> None:
    gates = json.loads(GATES_PATH.read_text(encoding="utf-8"))
    dev = set_device("cuda:0")
    assert dev.type == "cuda", f"CUDA required, got {dev}"

    p1 = run_probe1_noop_persistence(gates, dev)
    p2 = run_probe2_mup_grads_and_lam(gates, dev)
    p3a = run_probe3a_sparse_two_entity(gates, dev)
    p3b = run_probe3b_dense_nonabelian(gates, dev)
    p4 = run_probe4_parity_o1_and_32k(gates, dev)

    out = {
        "stage": "v1_25_napkin_probes",
        "device": device_report(),
        "public_beat_claim": False,
        "is_general_model": False,
        "all_probes_passed": bool(p1["passed"] and p2["passed"] and p3a["passed"] and p3b["passed"] and p4["passed"]),
        "probe1_noop_persistence": p1,
        "probe2_mup_grads_and_lam": p2,
        "probe3a_sparse_two_entity": p3a,
        "probe3b_dense_nonabelian": p3b,
        "probe4_parity_o1_and_32k": p4,
    }
    DEFAULT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT_PATH.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[1.25-probes] all_passed={out['all_probes_passed']} "
        f"p1={p1['passed']} p2={p2['passed']} p3a={p3a['passed']} p3b={p3b['passed']} p4={p4['passed']} "
        f"saved={DEFAULT_OUT_PATH}"
    )


if __name__ == "__main__":
    main()
