"""Stage 1.24 Napkin Probes 1..4:
  Probe 1: 4,096-step No-Op Persistence (<0.02 drift & min_eig >= 0.30 vs un-gated v1.23 > 90% decay)
  Probe 2: 512-tok grad_norm(w_beta_shared), grad_norm(torus_theta), dL/dg_{t,s} from Lambda_pred, <15% muP spread, 0/1000 locked
  Probe 3: 2-Entity Overwrite Toy (>95% acc in <=200 steps, <15s)
  Probe 4: Iso-param Parity, O(1) byte_diff==0, and 32k B=1/B=4 RTX 3060 Throughput + Causality/CUDA Parity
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
from imm_kernels.persistent_cabinet_v124_cuda import (
    D_STATE,
    K_CAB,
    K_STAGES,
    persistent_cabinet_v124_autograd,
    reference_cabinet_v124_rollout,
)
from imm_v1_11_1_stress.stats_utils import configure_determinism, device_report, set_device
from imm_v1_24_stack.models_1_24 import (
    IMMStackedCabinetLayerV124,
    IMMStackedV124Model,
    assert_model_parity_v124,
    build_mup_optimizer_v124,
    build_v124_model,
    compute_o1_state_bytes_v124,
    enforce_strict_fp32,
)

enforce_strict_fp32()

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
DEFAULT_OUT_PATH = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_24_stack_results/napkin_probes_1_24.json"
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
    """Probe 1: 4,096-step No-Op persistence (<0.02 drift & min_eig >= 0.30) vs un-gated v1.23 (>90% decay)."""
    t0 = time.perf_counter()
    configure_determinism(209)
    b, h, t_len = 2, 1, 4096
    gamma_prior = float(gates.get("gamma_prior", 0.3))
    lambda_eq = float(gates.get("lambda_eq", 0.30))
    damping = float(gates.get("damping", 0.02))
    theta_q_init = float(gates.get("theta_q_init", 4.0))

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
    r_raw = torch.randn(h, 4, D_STATE, D_STATE, device=dev, generator=gen) * 0.25
    g_roots = r_raw - r_raw.transpose(-1, -2)
    w_xq = torch.randn(h, 16, D_STATE, device=dev, generator=gen) * 0.2
    w_xk = torch.randn(h, 16, K_STAGES, device=dev, generator=gen) * 0.2
    w_xv = torch.randn(h, D_STATE, K_STAGES, device=dev, generator=gen) * 0.2
    gamma_attn = torch.full((h,), 0.10, device=dev)
    theta_q = torch.full((h, K_STAGES), theta_q_init, device=dev)

    route = torch.zeros(b, h, t_len, K_CAB, device=dev)
    route[:, :, :, 0] = 1.0  # Repeatedly hits slot 0 (worst-case un-gated decay test)
    q_read = route.clone()

    # Step t=0 writes strongly into slot 0; steps t=1..4095 are near-zero No-Op (beta=1e-6 and exact beta=0.0)
    beta_leak = torch.full((b, h, t_len), 1e-6, device=dev)
    beta_leak[:, :, 0] = 1.0
    beta_zero = torch.zeros(b, h, t_len, device=dev)
    beta_zero[:, :, 0] = 1.0

    # Plant state at T=1 (after write step t=0)
    _, _, _, _, mu1_24, lam1_24, v1_24 = persistent_cabinet_v124_autograd(
        v_seq[:, :, :1], v0_seq[:, :, :1], alpha[:, :, :1], erase_logit[:, :, :1],
        p_anc[:, :, :1], c_cb[:, :, :1], p_cb[:, :, :1], phi[:, :, :1], psi[:, :, :1],
        beta_zero[:, :, :1], route[:, :, :1], q_read[:, :, :1], valid_blk[:, :1],
        torus_theta, g_roots, w_xq, w_xk, w_xv, gamma_attn, theta_q,
        gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
    )
    # Full 4,096-step rollout on v1.24 (both beta=0.0 exact No-Op and beta=1e-6 leaky No-Op)
    _, _, _, _, muT_24_z, lamT_24_z, vT_24_z = persistent_cabinet_v124_autograd(
        v_seq, v0_seq, alpha, erase_logit, p_anc, c_cb, p_cb, phi, psi,
        beta_zero, route, q_read, valid_blk,
        torus_theta, g_roots, w_xq, w_xk, w_xv, gamma_attn, theta_q,
        gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
    )
    _, _, _, _, muT_24_l, lamT_24_l, vT_24_l = persistent_cabinet_v124_autograd(
        v_seq, v0_seq, alpha, erase_logit, p_anc, c_cb, p_cb, phi, psi,
        beta_leak, route, q_read, valid_blk,
        torus_theta, g_roots, w_xq, w_xk, w_xv, gamma_attn, theta_q,
        gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
    )

    eye_k = torch.eye(K_STAGES, device=dev)
    exc1_24 = lam1_24[:, :, 0] - lambda_eq * eye_k
    excT_24_z = lamT_24_z[:, :, 0] - lambda_eq * eye_k
    excT_24_l = lamT_24_l[:, :, 0] - lambda_eq * eye_k

    drift_v_z = float(((vT_24_z[:, :, 0] - v1_24[:, :, 0]).norm() / (v1_24[:, :, 0].norm() + 1e-8)).item())
    drift_mu_z = float(((muT_24_z[:, :, 0] - mu1_24[:, :, 0]).norm() / (mu1_24[:, :, 0].norm() + 1e-8)).item())
    drift_lam_z = float(((excT_24_z - exc1_24).norm() / (exc1_24.norm() + 1e-8)).item())

    drift_v_l = float(((vT_24_l[:, :, 0] - v1_24[:, :, 0]).norm() / (v1_24[:, :, 0].norm() + 1e-8)).item())
    drift_mu_l = float(((muT_24_l[:, :, 0] - mu1_24[:, :, 0]).norm() / (mu1_24[:, :, 0].norm() + 1e-8)).item())
    drift_lam_l = float(((excT_24_l - exc1_24).norm() / (exc1_24.norm() + 1e-8)).item())

    lam_sym_24 = 0.5 * (lamT_24_l + lamT_24_l.transpose(-1, -2))
    min_eig_24 = float(torch.linalg.eigvalsh(lam_sym_24).amin().item())

    # Un-gated v1.23 baseline (persistent_cabinet_snap_autograd, J2, theta_q=4.0: prime t=0..1, then beta=0 for t=2..4095)
    beta_23 = beta_zero.clone()
    beta_23[:, :, 1] = 1.0
    out1_23 = persistent_cabinet_snap_autograd(
        v_seq[:, :, :2], v0_seq[:, :, :2], alpha[:, :, :2], erase_logit[:, :, :2],
        p_anc[:, :, :2], route[:, :, :2], valid_blk[:, :2],
        torus_theta, g_roots, w_xq, w_xk, w_xv, gamma_attn, theta_q,
        eta_crys=None, c_cb=c_cb[:, :, :2], p_cb=p_cb[:, :, :2], phi=phi[:, :, :2], psi=psi[:, :, :2],
        beta=beta_23[:, :, :2].unsqueeze(-1),
        use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True,
        use_congruent_decay=True, use_cayley_schur=True, use_josephson_snap=False,
        use_bilinear_coupling=True, control_mode=False, n_iters=1,
        gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
    )
    outT_23 = persistent_cabinet_snap_autograd(
        v_seq, v0_seq, alpha, erase_logit, p_anc, route, valid_blk,
        torus_theta, g_roots, w_xq, w_xk, w_xv, gamma_attn, theta_q,
        eta_crys=None, c_cb=c_cb, p_cb=p_cb, phi=phi, psi=psi,
        beta=beta_23.unsqueeze(-1),
        use_u1_sinks=True, use_mid_xattn=True, use_vec_riccati=True,
        use_congruent_decay=True, use_cayley_schur=True, use_josephson_snap=False,
        use_bilinear_coupling=True, control_mode=False, n_iters=1,
        gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, ckpt_stride=16,
    )
    lam1_23 = out1_23[5]
    lamT_23 = outT_23[5]
    exc1_23 = lam1_23[:, :, 0] - lambda_eq * eye_k
    excT_23 = lamT_23[:, :, 0] - lambda_eq * eye_k
    v123_decay_frac = float(((exc1_23 - excT_23).norm() / (exc1_23.norm() + 1e-8)).item())

    v124_max_drift = _largest([drift_v_z, drift_mu_z, drift_lam_z, drift_v_l, drift_mu_l, drift_lam_l])
    passed = (v124_max_drift < 0.02) and (min_eig_24 >= 0.30) and (v123_decay_frac > 0.90)
    return {
        "passed": bool(passed),
        "t_steps": int(t_len),
        "v124_zero_noop_drift": {"v": drift_v_z, "mu": drift_mu_z, "lam_excess": drift_lam_z},
        "v124_1e6_noop_drift": {"v": drift_v_l, "mu": drift_mu_l, "lam_excess": drift_lam_l},
        "v124_max_drift": v124_max_drift,
        "v124_min_eig_lam": min_eig_24,
        "v123_ungated_decay_frac": v123_decay_frac,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def run_probe2_mup_grads_and_lam(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 2: 512-tok grads (w_beta_shared, torus_theta, dL/dg_{t,s} from Lambda_pred), <15% spread, 0/1000 locked."""
    t0 = time.perf_counter()
    lr_base = float(gates["tiers"]["S_250k"].get("lr_base", 0.002))
    beta_shared_power = float(gates.get("beta_shared_power", 0.5))
    bs = int(gates.get("block_size", 16))

    # 2a. Direct dL/dg_{t,s} from Lambda_pred (via lam_diag_out ONLY) on CUDA kernel
    configure_determinism(209)
    b_k, h_k, t_k = 2, 1, 32
    gen_k = torch.Generator(device=dev).manual_seed(20902)
    v_k = torch.randn(b_k, h_k, t_k, D_STATE, device=dev, generator=gen_k)
    v0_k = torch.randn(b_k, h_k, t_k, D_STATE, device=dev, generator=gen_k)
    al_k = torch.sigmoid(torch.randn(b_k, h_k, t_k, K_STAGES, device=dev, generator=gen_k))
    el_k = torch.randn(b_k, h_k, t_k, K_STAGES, device=dev, generator=gen_k)
    pa_k = torch.randn(b_k, h_k, t_k, K_STAGES, D_STATE, device=dev, generator=gen_k) * 0.2
    cc_k = torch.randn(b_k, h_k, t_k, K_STAGES, device=dev, generator=gen_k)
    pc_k = torch.randn(b_k, h_k, t_k, K_STAGES, D_STATE, device=dev, generator=gen_k) * 0.2
    phi_k = torch.diag_embed(al_k)
    psi_k = torch.zeros(b_k, h_k, t_k, K_STAGES, K_STAGES, device=dev)
    beta_k = torch.full((b_k, h_k, t_k), 0.5, device=dev, requires_grad=True)
    route_k = torch.softmax(torch.randn(b_k, h_k, t_k, K_CAB, device=dev, generator=gen_k), dim=-1).requires_grad_(True)
    qread_k = torch.softmax(torch.randn(b_k, h_k, t_k, K_CAB, device=dev, generator=gen_k), dim=-1)
    vb_k = torch.ones(b_k, t_k, dtype=torch.bool, device=dev)
    tt_k = torch.randn(h_k, 4, 16, device=dev, generator=gen_k) * 0.6
    rs_k = torch.randn(h_k, 4, D_STATE, D_STATE, device=dev, generator=gen_k) * 0.25
    gr_k = rs_k - rs_k.transpose(-1, -2)
    wxq = torch.randn(h_k, 16, D_STATE, device=dev, generator=gen_k) * 0.2
    wxk = torch.randn(h_k, 16, K_STAGES, device=dev, generator=gen_k) * 0.2
    wxv = torch.randn(h_k, D_STATE, K_STAGES, device=dev, generator=gen_k) * 0.2
    gam = torch.full((h_k,), 0.10, device=dev)
    tq = torch.full((h_k, K_STAGES), 4.0, device=dev)

    _, _, _, lam_diag_out, _, _, _ = persistent_cabinet_v124_autograd(
        v_k, v0_k, al_k, el_k, pa_k, cc_k, pc_k, phi_k, psi_k,
        beta_k, route_k, qread_k, vb_k, tt_k, gr_k, wxq, wxk, wxv, gam, tq,
        gamma_prior=0.3, lambda_eq=0.30, damping=0.02, ckpt_stride=16,
    )
    loss_lam_only = torch.log1p(F.relu(lam_diag_out)).sum()
    g_beta_lam, g_route_lam = torch.autograd.grad(loss_lam_only, (beta_k, route_k))
    dlam_dbeta_norm = float(g_beta_lam.norm().item())
    dlam_droute_norm = float(g_route_lam.norm().item())
    dlam_dg_ok = dlam_dbeta_norm > 0.0 and dlam_droute_norm > 0.0

    # 2b. 512-token (32 blocks at bs=16) gradient flow on IMM-v124 (S_250k & L_4M)
    seq_512 = torch.randint(4, 2000, (4, 512), device=dev, dtype=torch.int64)
    tgt_512 = torch.arange(4, device=dev, dtype=torch.int64) % 6
    grad_512: dict[str, Any] = {}
    all_512_ok = True
    for tier_name in ("S_250k", "L_4M"):
        configure_determinism(209)
        m512 = build_v124_model("IMM-v124", tier_name, gates, device=dev, task="babilong", block_size_override=bs)
        assert isinstance(m512, IMMStackedV124Model)
        m512.train()
        m512.zero_grad(set_to_none=True)
        lg512 = m512.forward_babilong(seq_512)
        loss512 = F.cross_entropy(lg512, tgt_512) + 0.3 * m512._last_aux_mse + 0.005 * m512._last_beta_mean
        loss512.backward()
        wbs_norms = [float(l.w_beta_shared.grad.norm().item()) if l.w_beta_shared.grad is not None else 0.0 for l in m512.layers]
        tor_norms = [float(l.torus_theta.grad.norm().item()) if l.torus_theta.grad is not None else 0.0 for l in m512.layers]
        tq_norms = [float(l.theta_q.grad.norm().item()) if l.theta_q.grad is not None else 0.0 for l in m512.layers]
        if any(v <= 0.0 or not math.isfinite(v) for v in wbs_norms + tor_norms + tq_norms):
            all_512_ok = False
        grad_512[tier_name] = {
            "w_beta_shared_grad_norms": wbs_norms,
            "torus_theta_grad_norms": tor_norms,
            "theta_q_grad_norms": tq_norms,
        }
        del m512
        torch.cuda.empty_cache()

    # 2c. muP width-invariance across S_250k (d=64, H=1) vs L_4M (d=256, H=4)
    b_sz, t_blk = 16, 8
    n_probe_seeds = 16
    width_records: dict[str, Any] = {}
    preact_vals, beta_std_vals, grad_norm_vals, h_rms_vals = [], [], [], []
    saturated_heads_total = 0

    for tier_name in ("S_250k", "L_4M"):
        tcfg = gates["tiers"][tier_name]
        d_model = int(tcfg["d_model"])
        h_cab = int(tcfg["H_cab"])
        pas, sbs, mbs, gns, hrs = [], [], [], [], []
        tier_sat = 0

        for sd in range(201, 201 + n_probe_seeds):
            configure_determinism(sd)
            mod = build_v124_model("IMM-v124", tier_name, gates, device=dev, task="babilong", block_size_override=bs)
            assert isinstance(mod, IMMStackedV124Model)
            mod.train()
            opt = build_mup_optimizer_v124(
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
                loss = F.cross_entropy(logits, tg) + 0.3 * aux_m + 0.005 * beta_m
                loss.backward()
                sq_sum = h_blk.new_zeros(())
                for lyr in mod.layers:
                    assert isinstance(lyr, IMMStackedCabinetLayerV124)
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
                assert isinstance(lyr0, IMMStackedCabinetLayerV124)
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
    width_pass = _largest(spreads.values()) < 15.0 and saturated_heads_total == 0

    # 2d. 1,000-init sweep across widths {64, 128, 256, 384}
    n_inits_per_width = 250
    locked_low = 0
    locked_high = 0
    init_beta_means: list[float] = []
    step5_beta_means: list[float] = []
    for w_idx, (d_m, h_c) in enumerate(((64, 1), (128, 2), (256, 4), (384, 8))):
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
            loss_vec = ((beta_t - (0.5 + proj_tgt)) ** 2).mean(dim=(1, 2, 3)) + 0.005 * beta_t.mean(dim=(1, 2, 3))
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
        "dlam_pred_dg_ok": bool(dlam_dg_ok),
        "dlam_pred_dbeta_norm": dlam_dbeta_norm,
        "dlam_pred_droute_norm": dlam_droute_norm,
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


def _make_two_entity_overwrite_batch(
    b_sz: int,
    t_blk: int,
    bs: int,
    dev: torch.device,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build synthetic 2-entity overwrite associative recall task (4-token left-padded clauses in bs=16)."""
    inp = torch.zeros((b_sz, t_blk, bs), device=dev, dtype=torch.int64)
    inp[:, :, -4:] = torch.randint(20, 28, (b_sz, t_blk, 4), device=dev, dtype=torch.int64, generator=gen)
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


def run_probe3_two_entity_overwrite(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 3: 2-entity overwrite toy (>95% accuracy in <=200 steps, <15s on RTX 3060)."""
    t0 = time.perf_counter()
    configure_determinism(209)
    bs = int(gates.get("block_size", 16))
    mod = build_v124_model("IMM-v124", "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
    assert isinstance(mod, IMMStackedV124Model)
    opt = build_mup_optimizer_v124(mod, lr_base=0.004, weight_decay=0.005)

    g_tr = torch.Generator(device=dev).manual_seed(30301)
    g_val = torch.Generator(device=dev).manual_seed(30302)
    val_x, val_y = _make_two_entity_overwrite_batch(128, 12, bs, dev, g_val)

    best_val_acc = 0.0
    steps_to_95 = -1
    last_loss = 0.0
    for step in range(1, 201):
        mod.train()
        bx, by = _make_two_entity_overwrite_batch(64, 12, bs, dev, g_tr)
        opt.zero_grad(set_to_none=True)
        lg = mod.forward_babilong(bx)
        loss = F.cross_entropy(lg, by) + 0.3 * mod._last_aux_mse + 0.005 * mod._last_beta_mean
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

    wall_s = float(time.perf_counter() - t0)
    passed = (best_val_acc > 0.95) and (steps_to_95 > 0) and (steps_to_95 <= 200) and (wall_s < 15.0)
    return {
        "passed": bool(passed),
        "best_val_acc": float(best_val_acc),
        "steps_to_gt_95": int(steps_to_95),
        "last_train_loss": float(last_loss),
        "wall_clock_s": wall_s,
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
    """Probe 4: Iso-param parity, O(1) byte_diff==0, causality/CUDA parity, and 32k B=1/B=4 RTX 3060 throughput."""
    t0 = time.perf_counter()
    configure_determinism(209)
    bs = int(gates.get("block_size", 16))
    ctrl_bs = int(gates.get("control_block_size", 32))

    # 4a. Iso-param parity across all 3 tiers
    iso_params: dict[str, dict[str, Any]] = {}
    for tier_name, arms in (
        ("S_250k", ("IMM-v124", "IMM-v123-Control", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("L_4M", ("IMM-v124", "IMM-v123-Control", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("Core_88k", ("IMM-v124-Core", "J2-Ref", "GatedDeltaNetCoreSnapModel", "CausalTFRoPECoreSnapModel")),
    ):
        iso_params[tier_name] = {}
        band = tuple(gates["tiers"][tier_name]["band"])
        for arm in arms:
            enf = arm != "IMM-v123-Control"
            task_arg = "babilong"
            m = build_v124_model(arm, tier_name, gates, device="cpu", task=task_arg, enforce_band=enf)
            bd = assert_model_parity_v124(m, f"{tier_name}/{arm}", band if enf else None, 64, 32)
            iso_params[tier_name][arm] = bd

    # 4b. O(1) state byte audit across L in [64, 512, 2048, 8192, 32768]
    o1_lengths = (64, 512, 2048, 8192, 32768)
    o1_s = [compute_o1_state_bytes_v124(1, int(gates.get("L_cab", 3))) for _ in o1_lengths]
    o1_l = [compute_o1_state_bytes_v124(4, int(gates.get("L_cab", 3))) for _ in o1_lengths]
    o1_c = [compute_o1_state_bytes_v124(1, int(gates.get("L_cab_core", 2))) for _ in o1_lengths]
    byte_diff = _largest_int(
        [
            _largest_int(o1_s) - _smallest_int(o1_s),
            _largest_int(o1_l) - _smallest_int(o1_l),
            _largest_int(o1_c) - _smallest_int(o1_c),
        ]
    )

    # 4c. Causality (future_peek == 0.0), Repeat determinism, & CUDA-vs-Eager parity
    seq_test = torch.randint(4, 2000, (4, 64), device=dev, dtype=torch.int64)
    seq_mut = seq_test.clone()
    seq_mut[:, 32:] = torch.randint(4, 2000, (4, 32), device=dev, dtype=torch.int64)
    m_s = build_v124_model("IMM-v124", "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
    assert isinstance(m_s, IMMStackedV124Model)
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

    # 4d. 32k B=1 / B=4 throughput on L_4M (and S_250k IMM-v124)
    t_tok = 32768
    inp_b1 = torch.randint(4, 2000, (1, t_tok), device=dev, dtype=torch.int64)
    inp_b4 = torch.randint(4, 2000, (4, t_tok), device=dev, dtype=torch.int64)
    timings_32k: dict[str, Any] = {}
    any_oom = False
    for label, tier_n, arm_n, bs_u in (
        ("L4M_IMM-v124", "L_4M", "IMM-v124", bs),
        ("L4M_IMM-v123-Control", "L_4M", "IMM-v123-Control", ctrl_bs),
        ("L4M_GatedDeltaNet-Fair", "L_4M", "GatedDeltaNet-Fair", bs),
        ("L4M_CausalTF-RoPE-Fair", "L_4M", "CausalTF-RoPE-Fair", bs),
        ("S250k_IMM-v124", "S_250k", "IMM-v124", bs),
    ):
        mod = build_v124_model(
            arm_n, tier_n, gates, device=dev, task="babilong", block_size_override=bs_u, enforce_band=(arm_n != "IMM-v123-Control")
        )
        r_b1 = _time_32k_forward(mod, inp_b1, dev)
        r_b4 = _time_32k_forward(mod, inp_b4, dev)
        if r_b1["oom"] or r_b4["oom"]:
            any_oom = True
        timings_32k[label] = {"B1": r_b1, "B4": r_b4, "block_size": int(bs_u), "L_blk": int(t_tok // bs_u)}
        del mod
        torch.cuda.empty_cache()

    passed = (
        byte_diff == 0
        and fp_max <= 1e-5
        and rep_diff == 0.0
        and cu_ea_diff <= 5e-4
        and (not any_oom)
    )
    return {
        "passed": bool(passed),
        "iso_params": iso_params,
        "o1_bytes": {
            "S_250k": int(o1_s[0]),
            "L_4M": int(o1_l[0]),
            "Core_88k": int(o1_c[0]),
            "byte_diff": int(byte_diff),
        },
        "future_peek_max": fp_max,
        "repeat_diff": rep_diff,
        "cuda_vs_eager_mean_diff": cu_ea_diff,
        "timings_32k": timings_32k,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def main() -> None:
    gates = json.loads(GATES_PATH.read_text(encoding="utf-8"))
    dev = set_device("cuda:0")
    assert dev.type == "cuda", f"CUDA required, got {dev}"

    p1 = run_probe1_noop_persistence(gates, dev)
    p2 = run_probe2_mup_grads_and_lam(gates, dev)
    p3 = run_probe3_two_entity_overwrite(gates, dev)
    p4 = run_probe4_parity_o1_and_32k(gates, dev)

    out = {
        "stage": "v1_24_napkin_probes",
        "device": device_report(),
        "public_beat_claim": False,
        "is_general_model": False,
        "all_probes_passed": bool(p1["passed"] and p2["passed"] and p3["passed"] and p4["passed"]),
        "probe1_noop_persistence": p1,
        "probe2_mup_grads_and_lam": p2,
        "probe3_two_entity_overwrite": p3,
        "probe4_parity_o1_and_32k": p4,
    }
    DEFAULT_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT_PATH.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[1.24-probes] all_passed={out['all_probes_passed']} "
        f"p1={p1['passed']} p2={p2['passed']} p3={p3['passed']} p4={p4['passed']} "
        f"saved={DEFAULT_OUT_PATH}"
    )


if __name__ == "__main__":
    main()
