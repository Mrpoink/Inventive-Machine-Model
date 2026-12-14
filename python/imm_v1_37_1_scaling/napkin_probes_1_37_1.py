"""Stage 1.37.1 Napkin Probes 1A, 1B, 2, 3 (+ Fused-vs-Unfused A/B & 0-5D TorchDispatchMode), 4A, 4B, 5 (Stage 0):
  Probe 1A: 4,096-step No-Op Persistence (a_raw=0 drift=0.0 all 7 states, a_raw=1e-5 drift <0.005, min_eig >= 0.30, occ in [0,1))
            + 16-step L0 fade decay >=99% + assert pack/unpack(Lambda_sym) max_diff == 0.0
  Probe 1B: a_raw=1.0, W_kv2lie=0 (T=32) fwd+bwd match J2 (persistent_cabinet_snap_autograd) <= 1e-5, cos >= 0.999999
  Probe 2:  Dual-GPU parity (cuda:0 full; cuda:1 tiny <150 MiB FP64 parity),
            step-0 grads on trainable Marshal/Bar/KV/Lie params, <12.0% Exact-C3 width spread (64..384, H=2..8; n_probe_seeds=16) for BOTH DualSpeed & Standard,
            0/1000 locked, DualSpeed init_a_0_L0 - init_a_0_L1 >= 0.05 & L0_mean_a_t - L1_mean_a_t >= 0.10
  Probe 3:  5-Tier +-3% non_emb parity, AST clean, monotonic O(1)=2004*H*L (4008/8016/16032/24048/32064 B; byte_diff==0), future_peek==0.0,
            all_5d_step_tensors_count==0 on fused forward, latency_ab_vs_unfused (S_250k..XL_10M 32k B=1/B=4 + T=512 B=64 train fwd<=1e-5, grad<=3e-5),
            32k B=1 <= 155.0ms/q & B=4 <= 52.0ms/q on RTX 3060 (cuda:1) + cuda:0 ref + gpu1 telemetry
  Probe 4A/4B & 5a Core_88k: tracked (unification_stage0_pass, non-blocking for stage1_unlocked)
  Probe 5b: seed=209 S_250k VAL-ONLY (scaling_stage0_pass):
            DualSpeed val_short>=0.485, a_fact_L1>=0.25, a_dist_L1<=0.20, a_diff_L1>=+0.18, corpus_dead_slots_frac<=0.125, err_unwritten_or_evicted_frac<=0.50
  stage1_unlocked = (1A & 1B & 2 & 3 PASS) AND scaling_stage0_pass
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
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
import math
import multiprocessing as mp
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_kernels.persistent_cabinet_snap_cuda import persistent_cabinet_snap_autograd
from imm_kernels.persistent_cabinet_v137_1_cuda import (
    _grad_metrics,
    _make_v137_1_inputs,
    _materialize_5d_for_v136,
    check_ast_zero_scaffold_v137_1,
    get_kernel_smem_attrs_v137_1,
    pack_spd8_upper,
    persistent_cabinet_v137_1_autograd,
    reference_cabinet_v137_1_rollout,
    unpack_spd8_upper,
    verify_kernel_parity_v137_1,
)
from imm_v1_11_1_stress.stats_utils import configure_determinism, nll_acc_from_logits, set_device
from imm_v1_11_1_stress.worlds_stress import build_stress_suite, prepare_stress_inputs
from imm_v1_12_tournament.tournament import _composite_score, _val_slices_from_outs
from imm_v1_37_1_scaling.datasets_1_37_1 import load_v1_37_1_datasets
from imm_v1_37_1_scaling.diagnostics_1_37_1 import (
    _collect_slot_health_from_layers,
    evaluate_per_role_mup_v137_1,
    extract_babilong_diagnostics_v137_1,
    extract_core_diagnostics_v137_1,
)
from imm_v1_37_1_scaling.micro_pools_1_37_1 import (
    _eval_core_model,
    _train_bb_model_core,
    _train_core_arm_137,
    compute_aux_mse_v137_1,
    compute_beta_sparsity_loss_v137_1,
    eval_neural_bb,
)
from imm_v1_37_1_scaling.models_1_37_1 import (
    D_KEY,
    D_STATE,
    D_VAL,
    K_CAB,
    K_STAGES,
    IMMCoreV137_1Model,
    IMMDualSpeedSingleKernelLayerV137_1,
    IMMDualSpeedV137_1Model,
    assert_model_parity_v137_1,
    build_mup_optimizer_v137_1,
    build_v137_1_model,
    check_ast_zero_scaffold_v137_1_models,
    compute_o1_state_bytes_v137_1,
    enforce_strict_fp32,
)
from imm_v1_37_1_scaling.parity_attribution_1_37_1 import _fp64_full_model_attribution

enforce_strict_fp32()

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
PUBLIC_OUT_DIR = Path("public/data/v1_37_1_scaling")
DEFAULT_OUT_PATH = PUBLIC_OUT_DIR / "napkin_probes_1_37_1.json"
DEFAULT_LEDGER_PATH = PUBLIC_OUT_DIR / "stage0_revision_ledger.json"
_STAGE0_MODEL_SIGNATURE = "Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)"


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


def _query_gpu_telemetry(gpu_id: int = 1) -> dict[str, Any]:
    """Query free VRAM (MiB) and SM clock (MHz) via nvidia-smi without allocating GPU memory."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={int(gpu_id)}",
                "--query-gpu=memory.free,clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5.0,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu1_free_mib": float(parts[0]),
            "gpu1_sm_clock_mhz": float(parts[1]),
        }
    except Exception:
        free_b, _ = torch.cuda.mem_get_info(gpu_id)
        return {
            "gpu1_free_mib": float(free_b / (1024.0 ** 2)),
            "gpu1_sm_clock_mhz": None,
        }


def _verify_fp64_parity_tiny_cuda1(dev: torch.device) -> dict[str, Any]:
    """Tiny <150 MiB FP64 parity check on cuda:1 (B<=2, T<=32 only, rho_persist={1.0, exp(-16/48)})."""
    torch.cuda.set_device(dev)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    ast_res = check_ast_zero_scaffold_v137_1()
    assert ast_res["passed"], f"AST violations: {ast_res['violations']}"
    rho_fade = math.exp(-16.0 / 48.0)

    cases = [
        (1, None, 16, 16, False, False, False, False, False, False, False),
        (2, 1, 24, 16, True, True, True, True, True, False, True),
        (2, 2, 32, 8, False, True, True, True, False, False, True),
        (2, 4, 32, 16, True, True, True, False, True, False, False),
        (2, 4, 20, 16, True, True, True, True, False, True, True),
    ]
    fp64_parity: list[dict[str, Any]] = []
    worst_pack_diff = 0.0
    for fp_val in (1.0, rho_fade):
        for b, h_spec, t_len, c_st, use_init, use_p0, use_o0, seq_kv, bcast_kv0, use_araw, use_ka in cases:
            h_id = 0 if h_spec is None else h_spec
            g_case = torch.Generator(device="cpu").manual_seed(
                20959 + b * 1000 + t_len * 31 + h_id + c_st + int(use_araw) + int(use_ka) * 7
            )
            inp = _make_v137_1_inputs(
                b, h_spec, t_len, dev, g_case,
                use_init=use_init, use_phi0=use_p0, use_occ0=use_o0,
                seq_kv_params=seq_kv, broadcast_kv0=bcast_kv0,
                use_a_raw_override=use_araw, use_k_anchor=use_ka,
            )
            out_ref = reference_cabinet_v137_1_rollout(**inp, rho_persist=fp_val)
            out_cu = persistent_cabinet_v137_1_autograd(**inp, ckpt_stride=c_st, rho_persist=fp_val)
            diff_idx = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
            fwd_diff = sorted([float(torch.amax((out_ref[i].float() - out_cu[i].float()).abs()).item()) for i in diff_idx])[-1]
            pk_d = float(torch.amax((unpack_spd8_upper(pack_spd8_upper(out_cu[10])) - out_cu[10]).abs()).item())
            assert pk_d == 0.0, f"cuda:1 pack/unpack diff={pk_d}"
            if pk_d > worst_pack_diff:
                worst_pack_diff = pk_d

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
            for nm, r_t, g_t in zip(names, gr_ref, gr_cu):
                assert r_t is not None and g_t is not None, f"Missing grad {nm}"
                abs_d, rel_n, cos, rn = _grad_metrics(r_t, g_t)
                if rn >= 1e-3 and rel_n > worst_rel:
                    worst_rel = rel_n
                elif rn < 1e-3:
                    assert abs_d <= 1e-6, f"Near-zero grad diff {abs_d} for {nm}"
                if cos < worst_cos:
                    worst_cos = cos
            assert fwd_diff <= 1e-5
            assert worst_rel <= 3e-5
            assert worst_cos >= 0.9999999
            fp64_parity.append({"rho_persist": fp_val, "fwd_diff": fwd_diff, "max_rel_grad": worst_rel, "min_cos": worst_cos})
            del inp, out_ref, out_cu, weights, gr_ref, gr_cu

    peak_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
    assert peak_mib < 150.0, f"cuda:1 tiny parity exceeded 150 MiB: {peak_mib:.2f} MiB"
    torch.cuda.empty_cache()
    return {
        "device": torch.cuda.get_device_name(dev),
        "capability": list(torch.cuda.get_device_capability(dev)),
        "ast_violations": ast_res["violation_count"],
        "fp64_max_fwd": _largest([c["fwd_diff"] for c in fp64_parity]),
        "fp64_max_rel_grad": _largest([c["max_rel_grad"] for c in fp64_parity]),
        "fp64_min_cos": _smallest([c["min_cos"] for c in fp64_parity]),
        "pack_unpack_lam_max_diff": worst_pack_diff,
        "peak_vram_mib": peak_mib,
    }


def run_probe1a_noop_persistence(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 1A: 4,096-step No-Op persistence (rho_persist=1.0) + 16-step L0 fade + pack/unpack(Lambda_sym)==0.0."""
    t0 = time.perf_counter()
    configure_determinism(209)
    b, h, t_len = 2, 1, 4096
    gamma_prior = float(gates.get("gamma_prior", 0.3))
    lambda_eq = float(gates.get("lambda_eq", 0.30))
    damping = float(gates.get("damping", 0.02))
    theta_q_init = float(gates.get("theta_q_init", 3.0))
    temp_r = float(gates.get("temp_r", 4.0))
    c_m = 2.25
    k_m = 2.00
    g_vip = 2.20
    e_vip = 1.60
    b_bar_v = 0.25
    b_open_v = 0.35
    rho_v = float(gates.get("rho_ptr_init", 0.92))
    rho_fade = math.exp(-16.0 / 48.0)

    with torch.no_grad():
        gen = torch.Generator(device=dev).manual_seed(20901)
        v_seq = torch.randn(b, h, t_len, D_STATE, device=dev, generator=gen) * 0.8
        v0_seq = torch.randn(b, h, t_len, D_STATE, device=dev, generator=gen) * 0.8
        alpha = torch.sigmoid(torch.randn(b, h, t_len, K_STAGES, device=dev, generator=gen))
        erase_logit = torch.full((b, h, t_len, K_STAGES), -1.5, device=dev)
        aw = torch.softmax(torch.randn(b, h, t_len, 8, device=dev, generator=gen), dim=-1)
        c_cb = torch.full((b, h, t_len, K_STAGES), -0.5, device=dev)
        pi_m = torch.softmax(torch.randn(b, h, t_len, 4, device=dev, generator=gen), dim=-1)
        phi_mix = torch.softmax(torch.randn(b, h, t_len, 8, device=dev, generator=gen), dim=-1)
        psi_mix = torch.softmax(torch.randn(b, h, t_len, 8, device=dev, generator=gen), dim=-1)
        anchor_bank = torch.randn(h, 8, K_STAGES, D_STATE, device=dev, generator=gen) * 0.2
        P_km = torch.randn(h, 4, K_STAGES, D_STATE, device=dev, generator=gen) * 0.2
        phi_mat = torch.zeros(h, 8, K_STAGES, K_STAGES, device=dev)
        psi_mat = torch.zeros(h, 8, K_STAGES, K_STAGES, device=dev)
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

        z_patron = torch.randn(b, h, t_len, device=dev, generator=gen) * 0.5
        z_vip = torch.randn(b, h, t_len, device=dev, generator=gen) * 0.5
        z_turn = torch.randn(b, h, t_len, device=dev, generator=gen) * 0.5
        theta_C = torch.full((h,), math.log(c_m / (8.0 - c_m)), device=dev)
        theta_kappa = torch.full((h,), math.log(math.expm1(k_m)), device=dev)
        theta_vip = torch.full((h,), math.log(math.expm1(g_vip)), device=dev)
        eta_vip = torch.full((h,), e_vip, device=dev)
        b_bar = torch.full((h,), b_bar_v, device=dev)
        b_open = torch.full((h,), b_open_v, device=dev)

        k_t = F.normalize(torch.randn(b, h, t_len, D_KEY, device=dev, generator=gen), p=2, dim=-1)
        q_t = F.normalize(torch.randn(b, h, t_len, D_KEY, device=dev, generator=gen), p=2, dim=-1)
        v_t = F.normalize(torch.randn(b, h, t_len, D_VAL, device=dev, generator=gen), p=2, dim=-1, eps=1e-6)
        z_slot = torch.zeros(h, K_CAB, device=dev)
        z_read = torch.zeros(h, K_CAB, device=dev)
        theta_rho = torch.full((h,), math.log(rho_v / (1.0 - rho_v)), device=dev)
        kappa_ptr = torch.full((h,), float(gates.get("kappa_ptr_init", 1.25)), device=dev)
        gamma_t = torch.full((b, h, t_len), 0.55, device=dev)
        u_slot = torch.randn(b, h, t_len, D_KEY, device=dev, generator=gen) * 0.2
        w_kv2lie = torch.randn(h, D_STATE, D_VAL, device=dev, generator=gen) * (0.5 / math.sqrt(float(D_VAL)))
        km0 = torch.eye(K_CAB, D_KEY, device=dev).unsqueeze(0).expand(h, K_CAB, D_KEY).contiguous()
        k_anchor = F.normalize(torch.randn(h, K_CAB, D_KEY, device=dev, generator=gen), p=2, dim=-1)
        vm0 = torch.zeros(h, K_CAB, D_VAL, device=dev)
        phi0 = torch.full((h,), 2.0 * math.pi, device=dev)
        occ0 = torch.full((h, K_CAB), 0.20, device=dev)

        a_zero = torch.zeros(b, h, t_len, device=dev)
        a_zero[:, :, :8] = 1.0
        a_leak = torch.full((b, h, t_len), 1e-5, device=dev)
        a_leak[:, :, :8] = 1.0

        out1 = persistent_cabinet_v137_1_autograd(
            v_seq[:, :, :8], v0_seq[:, :, :8], erase_logit[:, :, :8], aw[:, :, :8],
            c_cb[:, :, :8], pi_m[:, :, :8], alpha[:, :, :8], phi_mix[:, :, :8], psi_mix[:, :, :8], r_route[:, :, :8],
            z_patron[:, :, :8], z_vip[:, :, :8], z_turn[:, :, :8],
            theta_C, theta_kappa, theta_vip, eta_vip, b_bar, b_open,
            k_t[:, :, :8], q_t[:, :, :8], v_t[:, :, :8], z_slot, z_read,
            theta_rho, kappa_ptr, gamma_t[:, :, :8], u_slot[:, :, :8], w_kv2lie, km0, vm0, valid_blk[:, :8],
            torus_theta, g_roots, wxq, wxk, wxv, gam, theta_q,
            anchor_bank, P_km, phi_mat, psi_mat,
            phi_0=phi0, occ_0=occ0, a_raw_override=a_zero[:, :, :8],
            gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, temp_r=temp_r, ckpt_stride=16,
            K_anchor=k_anchor, rho_persist=1.0,
        )
        outZ = persistent_cabinet_v137_1_autograd(
            v_seq, v0_seq, erase_logit, aw, c_cb, pi_m, alpha, phi_mix, psi_mix, r_route,
            z_patron, z_vip, z_turn, theta_C, theta_kappa, theta_vip, eta_vip, b_bar, b_open,
            k_t, q_t, v_t, z_slot, z_read,
            theta_rho, kappa_ptr, gamma_t, u_slot, w_kv2lie, km0, vm0, valid_blk,
            torus_theta, g_roots, wxq, wxk, wxv, gam, theta_q,
            anchor_bank, P_km, phi_mat, psi_mat,
            phi_0=phi0, occ_0=occ0, a_raw_override=a_zero,
            gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, temp_r=temp_r, ckpt_stride=16,
            K_anchor=k_anchor, rho_persist=1.0,
        )
        outL = persistent_cabinet_v137_1_autograd(
            v_seq, v0_seq, erase_logit, aw, c_cb, pi_m, alpha, phi_mix, psi_mix, r_route,
            z_patron, z_vip, z_turn, theta_C, theta_kappa, theta_vip, eta_vip, b_bar, b_open,
            k_t, q_t, v_t, z_slot, z_read,
            theta_rho, kappa_ptr, gamma_t, u_slot, w_kv2lie, km0, vm0, valid_blk,
            torus_theta, g_roots, wxq, wxk, wxv, gam, theta_q,
            anchor_bank, P_km, phi_mat, psi_mat,
            phi_0=phi0, occ_0=occ0, a_raw_override=a_leak,
            gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, temp_r=temp_r, ckpt_stride=16,
            K_anchor=k_anchor, rho_persist=1.0,
        )

        lam1_utri = pack_spd8_upper(out1[10])
        assert tuple(lam1_utri.shape[-1:]) == (36,)
        outF = persistent_cabinet_v137_1_autograd(
            v_seq[:, :, 8:24], v0_seq[:, :, 8:24], erase_logit[:, :, 8:24], aw[:, :, 8:24],
            c_cb[:, :, 8:24], pi_m[:, :, 8:24], alpha[:, :, 8:24], phi_mix[:, :, 8:24], psi_mix[:, :, 8:24], r_route[:, :, 8:24],
            z_patron[:, :, 8:24], z_vip[:, :, 8:24], z_turn[:, :, 8:24],
            theta_C, theta_kappa, theta_vip, eta_vip, b_bar, b_open,
            k_t[:, :, 8:24], q_t[:, :, 8:24], v_t[:, :, 8:24], z_slot, z_read,
            theta_rho, kappa_ptr, gamma_t[:, :, 8:24], u_slot[:, :, 8:24], w_kv2lie,
            out1[6], out1[7], valid_blk[:, 8:24],
            torus_theta, g_roots, wxq, wxk, wxv, gam, theta_q,
            anchor_bank, P_km, phi_mat, psi_mat,
            phi_0=out1[4], occ_0=out1[5],
            a_raw_override=a_zero[:, :, 8:24],
            init_state=(out1[8], out1[9], lam1_utri, out1[11], out1[12], out1[13]),
            gamma_prior=gamma_prior, lambda_eq=lambda_eq, damping=damping, temp_r=temp_r, ckpt_stride=16,
            K_anchor=k_anchor, rho_persist=rho_fade,
        )

        _, _, _, _, phi1, occ1, km1, vm1, el1, mu1, lam1, _, _, _, _, _, _, _, _ = out1
        _, _, _, _, phiZ, occZ, kmZ, vmZ, elZ, muZ, lamZ, _, _, _, _, _, _, _, _ = outZ
        _, _, _, _, phiL, occL, kmL, vmL, elL, muL, lamL, _, _, _, _, _, _, _, _ = outL
        _, _, _, _, phiF, occF, kmF, vmF, elF, muF, lamF, _, _, _, _, _, _, _, _ = outF

        pack_unpack_diffs: list[float] = []
        lam_asyms: list[float] = []
        for lam_t in (lam1, lamZ, lamL, lamF):
            lam_sym_t = 0.5 * (lam_t + lam_t.transpose(-1, -2))
            lam_asyms.append(float((lam_t - lam_t.transpose(-1, -2)).abs().amax().item()))
            lam_rt_t = unpack_spd8_upper(pack_spd8_upper(lam_sym_t))
            pack_unpack_diffs.append(float((lam_rt_t - lam_sym_t).abs().amax().item()))
        pack_unpack_max_diff = _largest(pack_unpack_diffs)
        lam_asym_max = _largest(lam_asyms)
        assert pack_unpack_max_diff == 0.0, f"pack/unpack(Lambda_sym) max_diff={pack_unpack_max_diff} != 0.0"

        eye_k = torch.eye(K_STAGES, device=dev)
        exc1 = lam1 - lambda_eq * eye_k
        excZ = lamZ - lambda_eq * eye_k
        excL = lamL - lambda_eq * eye_k
        excF = lamF - lambda_eq * eye_k

        drift_phi_z = float(((phiZ - phi1).norm() / (phi1.norm() + 1e-8)).item())
        drift_occ_z = float(((occZ - occ1).norm() / (occ1.norm() + 1e-8)).item())
        drift_el_z = float(((elZ - el1).norm() / (el1.norm() + 1e-8)).item())
        drift_mu_z = float(((muZ - mu1).norm() / (mu1.norm() + 1e-8)).item())
        drift_lam_z = float(((excZ - exc1).norm() / (exc1.norm() + 1e-8)).item())
        drift_km_z = float(((kmZ - km1).norm() / (km1.norm() + 1e-8)).item())
        drift_vm_z = float(((vmZ - vm1).norm() / (vm1.norm() + 1e-8)).item())

        drift_phi_l = float(((phiL - phi1).norm() / (phi1.norm() + 1e-8)).item())
        drift_occ_l = float(((occL - occ1).norm() / (occ1.norm() + 1e-8)).item())
        drift_el_l = float(((elL - el1).norm() / (el1.norm() + 1e-8)).item())
        drift_mu_l = float(((muL - mu1).norm() / (mu1.norm() + 1e-8)).item())
        drift_lam_l = float(((excL - exc1).norm() / (exc1.norm() + 1e-8)).item())
        drift_km_l = float(((kmL - km1).norm() / (km1.norm() + 1e-8)).item())
        drift_vm_l = float(((vmL - vm1).norm() / (vm1.norm() + 1e-8)).item())

        fade_decays = {
            "occ": 1.0 - float(occF.double().norm().item() / (occ1.double().norm().item() + 1e-12)),
            "V_mem": 1.0 - float(vmF.double().norm().item() / (vm1.double().norm().item() + 1e-12)),
            "el": 1.0 - float(elF.double().norm().item() / (el1.double().norm().item() + 1e-12)),
            "mu": 1.0 - float(muF.double().norm().item() / (mu1.double().norm().item() + 1e-12)),
            "lam_excess": 1.0 - float(excF.double().norm().item() / (exc1.double().norm().item() + 1e-12)),
        }
        fade_min_decay = _smallest(fade_decays.values())
        fade_phi_drift = float((phiF - phi1).abs().amax().item())
        k_dist_before = float((km1.double() - k_anchor.unsqueeze(0).double()).norm().item())
        k_dist_after = float((kmF.double() - k_anchor.unsqueeze(0).double()).norm().item())

        lam_sym = 0.5 * (lamL + lamL.transpose(-1, -2))
        min_eig = float(torch.linalg.eigvalsh(lam_sym).amin().item())
        fade_min_eig = float(torch.linalg.eigvalsh(0.5 * (lamF + lamF.transpose(-1, -2))).amin().item())
        occ_bounds_ok = bool(
            (occZ >= 0.0).all() and (occZ < 1.0).all()
            and (occL >= 0.0).all() and (occL < 1.0).all()
            and (occF >= 0.0).all() and (occF < 1.0).all()
        )

    zero_max_drift = _largest([drift_phi_z, drift_occ_z, drift_el_z, drift_mu_z, drift_lam_z, drift_km_z, drift_vm_z])
    leak_max_drift = _largest([drift_phi_l, drift_occ_l, drift_el_l, drift_mu_l, drift_lam_l, drift_km_l, drift_vm_l])
    passed = (
        (zero_max_drift == 0.0)
        and (leak_max_drift < 0.005)
        and (min_eig >= 0.30)
        and (fade_min_eig >= 0.30)
        and (fade_min_decay >= 0.99)
        and (fade_phi_drift == 0.0)
        and (k_dist_after < k_dist_before)
        and (pack_unpack_max_diff == 0.0)
        and (lam_asym_max == 0.0)
        and occ_bounds_ok
    )
    return {
        "passed": bool(passed),
        "t_steps": int(t_len),
        "a0_drift": {
            "phi": drift_phi_z, "occ": drift_occ_z, "el": drift_el_z, "mu": drift_mu_z,
            "lam_excess": drift_lam_z, "K_mem": drift_km_z, "V_mem": drift_vm_z,
        },
        "a1e5_drift": {
            "phi": drift_phi_l, "occ": drift_occ_l, "el": drift_el_l, "mu": drift_mu_l,
            "lam_excess": drift_lam_l, "K_mem": drift_km_l, "V_mem": drift_vm_l,
        },
        "fade16_decay": {
            **fade_decays,
            "min_decay": fade_min_decay,
            "min_eig": fade_min_eig,
            "phi_drift": fade_phi_drift,
            "k_anchor_pull_ratio": 1.0 - (k_dist_after / (k_dist_before + 1e-12)),
        },
        "zero_max_drift": zero_max_drift,
        "leak_max_drift": leak_max_drift,
        "pack_unpack_lam_max_diff": pack_unpack_max_diff,
        "lam_asym_max_diff": lam_asym_max,
        "min_eig_lam": min_eig,
        "occ_in_0_1": occ_bounds_ok,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def _run_probe1b_on_device(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Run Probe 1B (a_raw=1.0, W_kv2lie=0, T=32) on one GPU vs exact IEEE FP64 ground truth (+ J2 diagnostic)."""
    t0 = time.perf_counter()
    torch.cuda.set_device(dev)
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

    t_137 = (out_137[0], out_137[9], out_137[10], out_137[11], out_137[12])
    t_fp64 = (out_fp64[0], out_fp64[9], out_fp64[10], out_fp64[11], out_fp64[12])
    t_snap = (out_snap[0], out_snap[4][:, :, 0], out_snap[5][:, :, 0], out_snap[7], out_snap[8])

    vhat_abs = float(torch.amax((t_137[0] - t_fp64[0]).abs()).item())
    mut_abs = float(torch.amax((t_137[1] - t_fp64[1]).abs()).item())
    lam_ref = t_fp64[2]
    lam_denom = torch.where(lam_ref.abs() > 1.0, lam_ref.abs(), torch.ones_like(lam_ref))
    lamt_rel = float(torch.amax(((t_137[2] - lam_ref).abs() / lam_denom)).item())
    vp_abs = float(torch.amax((t_137[3] - t_fp64[3]).abs()).item())
    jp_abs = float(torch.amax((t_137[4] - t_fp64[4]).abs()).item())
    max_fwd_diff = _largest([vhat_abs, mut_abs, lamt_rel, vp_abs, jp_abs])

    ws = [torch.randn(a.shape, device=dev, generator=gen) * 0.2 for a in t_137]
    loss_137 = sum((a * w).sum() for a, w in zip(t_137, ws))
    loss_fp64 = sum((b_t * w).sum() for b_t, w in zip(t_fp64, ws))
    loss_snap = sum((s_t * w).sum() for s_t, w in zip(t_snap, ws))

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
    g_137 = torch.autograd.grad(loss_137, shared_inps)
    g_fp64 = torch.autograd.grad(loss_fp64, shared_inps)
    g_snap = torch.autograd.grad(loss_snap, shared_inps)

    worst_rel_sym = 0.0
    worst_rel_rn = 0.0
    min_cos = 1.0
    worst_param = ""
    worst_param_rn = ""
    for nm, g1, g_ref in zip(shared_nms, g_137, g_fp64):
        rel_s, _ = _grad_rel_err(g_ref, g1)
        _, rel_rn, cos_64, rn = _grad_metrics(g_ref, g1)
        if rn >= 1e-3:
            if rel_s > worst_rel_sym:
                worst_rel_sym = rel_s
                worst_param = nm
            if rel_rn > worst_rel_rn:
                worst_rel_rn = rel_rn
                worst_param_rn = nm
        if cos_64 < min_cos:
            min_cos = cos_64

    snap_worst_rel = 0.0
    snap_min_cos = 1.0
    for nm, g1, g2 in zip(shared_nms, g_137, g_snap):
        rel_s, _ = _grad_rel_err(g2, g1)
        _, _, cos_64, rn_s = _grad_metrics(g2, g1)
        if rn_s >= 1e-3 and rel_s > snap_worst_rel:
            snap_worst_rel = rel_s
        if cos_64 < snap_min_cos:
            snap_min_cos = cos_64

    passed = (
        (max_fwd_diff <= 1e-5)
        and (worst_rel_sym <= 3e-5)
        and (min_cos >= 0.9999999)
    )
    return {
        "passed": bool(passed),
        "device": torch.cuda.get_device_name(dev),
        "reference": "exact_ieee_fp64",
        "v_hat_seq_abs": vhat_abs,
        "mu_T_abs": mut_abs,
        "Lambda_T_rel": lamt_rel,
        "v_prev_T_abs": vp_abs,
        "jac_prev_T_abs": jp_abs,
        "max_fwd_diff": max_fwd_diff,
        "max_rel_grad_err": worst_rel_sym,
        "max_rel_grad_err_rn": worst_rel_rn,
        "worst_param": worst_param,
        "worst_param_rn": worst_param_rn,
        "min_grad_cos": min_cos,
        "diag_vs_j2_snap": {
            "max_rel_grad_err": snap_worst_rel,
            "min_grad_cos": snap_min_cos,
        },
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def run_probe1b_j2_a1_limit(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 1B: a_raw=1.0, W_kv2lie=0, rho_persist=1.0 (T=32) verified vs exact IEEE FP64 ground truth on BOTH GPUs."""
    t0 = time.perf_counter()
    res0 = _run_probe1b_on_device(gates, dev)
    per_gpu: dict[str, Any] = {f"cuda:{dev.index or 0}": res0}
    both_ok = bool(res0["passed"])
    if torch.cuda.device_count() >= 2:
        d1 = torch.device("cuda:1")
        res1 = _run_probe1b_on_device(gates, d1)
        per_gpu["cuda:1"] = res1
        both_ok = bool(both_ok and res1["passed"])
        torch.cuda.set_device(dev)

    worst_fwd = _largest([r["max_fwd_diff"] for r in per_gpu.values()])
    worst_rel = _largest([r["max_rel_grad_err"] for r in per_gpu.values()])
    worst_rel_rn = _largest([r["max_rel_grad_err_rn"] for r in per_gpu.values()])
    min_cos = _smallest([r["min_grad_cos"] for r in per_gpu.values()])
    return {
        **res0,
        "passed": bool(both_ok),
        "both_gpus_passed": bool(both_ok),
        "max_fwd_diff": worst_fwd,
        "max_rel_grad_err": worst_rel,
        "max_rel_grad_err_rn": worst_rel_rn,
        "min_grad_cos": min_cos,
        "per_gpu": per_gpu,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def _step0_grads_for_arm(
    arm_name: str,
    gates: dict[str, Any],
    dev: torch.device,
) -> tuple[bool, dict[str, Any]]:
    bs = int(gates.get("block_size", 16))
    aux_w_l0 = float(gates.get("aux_mse_weight_L0", gates.get("aux_mse_weight", 0.15)))
    aux_w_l1 = float(gates.get("aux_mse_weight_L1", 0.0))
    configure_determinism(209)
    seq_512 = torch.randint(4, 2000, (4, 512), device=dev, dtype=torch.int64)
    tgt_512 = torch.arange(4, device=dev, dtype=torch.int64) % 6
    grad_512: dict[str, Any] = {}
    all_ok = True

    for tier_name in ("S_250k", "M_1M", "L_4M", "XL_10M"):
        configure_determinism(209)
        m512 = build_v137_1_model(arm_name, tier_name, gates, device=dev, task="babilong", block_size_override=bs)
        assert isinstance(m512, IMMDualSpeedV137_1Model)
        m512.train()
        m512.zero_grad(set_to_none=True)
        lg512 = m512.forward_babilong(seq_512)
        loss512 = (
            F.cross_entropy(lg512, tgt_512)
            + compute_aux_mse_v137_1(m512, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
            + compute_beta_sparsity_loss_v137_1(m512)
        )
        loss512.backward()

        def _gn(t: torch.Tensor) -> float:
            return float(t.grad.norm().item()) if t.grad is not None else 0.0

        was_norms = [_gn(l.w_a_shared) for l in m512.layers]
        wah_norms = [_gn(l.w_a_head) for l in m512.layers]
        tq_norms = [_gn(l.theta_q) for l in m512.layers]
        kv_wk_norms = [_gn(l.kv_wk.weight) for l in m512.layers]
        kv_wv_norms = [_gn(l.kv_wv.weight) for l in m512.layers]
        w2l_norms = [_gn(l.W_kv2lie) for l in m512.layers]
        bo_norms = [_gn(l.b_open) for l in m512.layers]
        tv_train_norms = [_gn(l.theta_vip) for l in m512.layers if l.theta_vip.requires_grad]
        ev_train_norms = [_gn(l.eta_vip) for l in m512.layers if l.eta_vip.requires_grad]
        bb_train_norms = [_gn(l.b_bar) for l in m512.layers if l.b_bar.requires_grad]
        frozen_none_ok = all(
            (p.grad is None)
            for l in m512.layers
            for p in (l.theta_C, l.theta_kappa, l.theta_vip, l.eta_vip, l.b_bar)
            if not p.requires_grad
        )
        ratios = [
            float((l._last_lie_out.pow(2).mean().sqrt() / (l._last_kv_out.pow(2).mean().sqrt() + 1e-8)).item())
            for l in m512.layers
        ]
        if not frozen_none_ok:
            all_ok = False
        if any(v <= 1e-3 or not math.isfinite(v) for v in kv_wk_norms + w2l_norms):
            all_ok = False
        if any(
            v <= 0.0 or not math.isfinite(v)
            for v in was_norms + wah_norms + tq_norms + kv_wv_norms + bo_norms + tv_train_norms + ev_train_norms + bb_train_norms
        ):
            all_ok = False
        if any((r < 0.50 or r > 2.00) for r in ratios):
            all_ok = False

        grad_512[tier_name] = {
            "w_a_shared_grad_norms": was_norms,
            "w_a_head_grad_norms": wah_norms,
            "theta_q_grad_norms": tq_norms,
            "kv_wk_grad_norms": kv_wk_norms,
            "kv_wv_grad_norms": kv_wv_norms,
            "W_kv2lie_grad_norms": w2l_norms,
            "b_open_grad_norms": bo_norms,
            "theta_vip_trainable_grad_norms": tv_train_norms,
            "eta_vip_trainable_grad_norms": ev_train_norms,
            "b_bar_trainable_grad_norms": bb_train_norms,
            "frozen_grads_none": bool(frozen_none_ok),
            "lie_to_kv_rms_ratios": ratios,
        }
        del m512
        torch.cuda.empty_cache()

    # Core_88k
    configure_determinism(209)
    core_arm = "IMM-DualSpeed-Core" if "DualSpeed" in arm_name else "IMM-Standard-Core"
    mc0 = build_v137_1_model(core_arm, "Core_88k", gates, device=dev)
    assert isinstance(mc0, IMMCoreV137_1Model)
    mc0.train()
    x_c0 = torch.randint(10, 60, (8, 16, 16), device=dev, dtype=torch.int64)
    rm_c0 = torch.zeros(8, 16, device=dev, dtype=torch.bool)
    y_c0 = torch.randint(0, 8, (8, 16), device=dev, dtype=torch.int64)
    lg_c0 = mc0.forward_stream(x_c0, rm_c0)
    loss_c0 = (
        F.cross_entropy(lg_c0.reshape(-1, 8), y_c0.reshape(-1))
        + compute_aux_mse_v137_1(mc0, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
        + compute_beta_sparsity_loss_v137_1(mc0)
    )
    loss_c0.backward()
    core_kv_wk = [float(l.kv_wk.weight.grad.norm().item()) if l.kv_wk.weight.grad is not None else 0.0 for l in mc0.layers]
    core_w2l = [float(l.W_kv2lie.grad.norm().item()) if l.W_kv2lie.grad is not None else 0.0 for l in mc0.layers]
    core_ev = [float(l.eta_vip.grad.norm().item()) for l in mc0.layers if l.eta_vip.requires_grad and l.eta_vip.grad is not None]
    core_bb = [float(l.b_bar.grad.norm().item()) for l in mc0.layers if l.b_bar.requires_grad and l.b_bar.grad is not None]
    core_ratios = [
        float((l._last_lie_out.pow(2).mean().sqrt() / (l._last_kv_out.pow(2).mean().sqrt() + 1e-8)).item())
        for l in mc0.layers
    ]
    for l_idx, (vk, vl) in enumerate(zip(core_kv_wk, core_w2l)):
        floor = 1e-4 if (l_idx > 0 and "DualSpeed" in arm_name) else 1e-3
        if vk <= floor or not math.isfinite(vk) or vl <= floor or not math.isfinite(vl):
            all_ok = False
    if any(v <= 0.0 or not math.isfinite(v) for v in core_ev + core_bb):
        all_ok = False
    if any((r < 0.50 or r > 2.00) for r in core_ratios):
        all_ok = False
    grad_512["Core_88k"] = {
        "kv_wk_grad_norms": core_kv_wk,
        "W_kv2lie_grad_norms": core_w2l,
        "eta_vip_trainable_grad_norms": core_ev,
        "b_bar_trainable_grad_norms": core_bb,
        "lie_to_kv_rms_ratios": core_ratios,
    }
    del mc0
    torch.cuda.empty_cache()
    return all_ok, grad_512


def run_probe2_mup_dual_gpu(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Probe 2: Dual-GPU parity (cuda:0 full, cuda:1 tiny <150MiB FP64), step-0 grads, <12.0% Exact-C3 ALL-8 spread (d=64..384, H=2..8, n=16) via evaluate_per_role_mup_v137_1, 0/1000 locked."""
    t0 = time.perf_counter()
    lr_base = float(gates.get("lr_base", 0.0028))
    z_patron_offset = float(gates.get("z_patron_offset", 0.0))
    g_wa_init = float(gates.get("g_wa_init", 0.95))
    spread_max = float(gates.get("mup_spread_max_pct", 12.0))

    kernel_parity: dict[str, Any] = {}
    kp0 = verify_kernel_parity_v137_1(dev)
    all_p0 = kp0["fp64_parity"] + kp0["dualspeed_parity"]
    kernel_parity[f"cuda:{dev.index or 0}"] = {
        "device": kp0["device_name"],
        "capability": kp0["capability"],
        "o1_bytes_per_head": kp0["o1_bytes_per_head"],
        "upgrade3_spd8_packing": kp0["upgrade3_spd8_packing"],
        "v137_1_vs_v136": kp0["v137_1_vs_v136"],
        "ast_violations": kp0["ast"]["violation_count"],
        "frozen_indep_backward": kp0["frozen_indep_backward"]["passed"],
        "fp64_max_fwd": _largest([c["fwd_diff"] for c in all_p0]),
        "fp64_max_rel_grad": _largest([c["max_rel_grad"] for c in all_p0]),
        "fp64_min_cos": _smallest([c["min_cos"] for c in all_p0]),
        "repeat_diff": kp0["repeat_diff"],
        "fade_repeat_diff": kp0["fade_repeat_diff"],
        "dualspeed_repeat_diff": kp0["dualspeed_repeat_diff"],
        "no_grad_ckpt_bytes": kp0["no_grad_ckpt_bytes"],
    }
    if torch.cuda.device_count() >= 2:
        d1 = torch.device("cuda:1")
        kernel_parity["cuda:1_tiny_fp64"] = _verify_fp64_parity_tiny_cuda1(d1)
    torch.cuda.set_device(dev)

    all_step0_ok_ds, grad_512_ds = _step0_grads_for_arm("IMM-DualSpeed", gates, dev)
    all_step0_ok_std, grad_512_std = _step0_grads_for_arm("IMM-Standard", gates, dev)
    all_step0_ok = bool(all_step0_ok_ds and all_step0_ok_std)

    mup_res = evaluate_per_role_mup_v137_1(gates, dev, spread_max_pct=spread_max, n_probe_seeds=16)
    width_ds = mup_res["dualspeed"]
    width_std = mup_res["standard"]
    width_pass = bool(mup_res["passed"])

    # 2d. 1,000-init Exact-C3 Headcount-Clicker open-gate sweep across monotonic widths {(64,2),(128,4),(256,6),(384,8)} (DualSpeed L0: b_open=+0.75)
    n_inits_per_width = 250
    locked_low = 0
    locked_high = 0
    init_a_means: list[float] = []
    init_a_stds: list[float] = []
    step5_a_means: list[float] = []
    p_l0 = gates.get("role_presets", {}).get("DualSpeed_L0", {})
    c_m_l0 = float(p_l0.get("C", 7.00))
    k_m_l0 = float(p_l0.get("kappa", 0.50))
    b_open_l0 = float(p_l0.get("b_open", 0.75))
    p_prev_0 = k_m_l0 * math.log1p(math.exp(0.0 - c_m_l0))
    for w_idx, (d_m, h_c) in enumerate(((64, 2), (128, 4), (256, 6), (384, 8))):
        m_d = float(d_m) / 64.0
        lr_c3 = lr_base / m_d
        g_gen = torch.Generator(device=dev).manual_seed(7000 + w_idx)
        h_syn = torch.randn(n_inits_per_width, 8, 8, d_m, device=dev, generator=g_gen)
        x_gate = h_syn * torch.rsqrt(h_syn.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        inv_sqrt_d = 1.0 / math.sqrt(float(d_m))

        w_sh = (g_wa_init * torch.randn(n_inits_per_width, d_m, 1, device=dev, generator=g_gen)).requires_grad_(True)
        w_hd = (g_wa_init * torch.randn(n_inits_per_width, d_m, h_c, device=dev, generator=g_gen)).requires_grad_(True)
        b_op = torch.full((n_inits_per_width, h_c), b_open_l0, device=dev, requires_grad=True)
        opt_i = torch.optim.AdamW(
            [
                {"params": [w_sh, w_hd], "lr": lr_c3, "weight_decay": 0.01},
                {"params": [b_op], "lr": lr_base, "weight_decay": 0.0},
            ]
        )
        proj_tgt = torch.randn(n_inits_per_width, 8, h_c, 8, device=dev, generator=g_gen) * 0.2

        def _marshal_a(z_sh: torch.Tensor, z_hd: torch.Tensor, b_o: torch.Tensor) -> torch.Tensor:
            zp = (z_sh + z_hd).permute(0, 1, 3, 2) + z_patron_offset
            ua = zp + b_o.view(n_inits_per_width, 1, h_c, 1) - p_prev_0
            sig = torch.sigmoid(ua)
            ar = sig * sig
            return (1.05 * ar * ar) / (ar + 0.05)

        with torch.no_grad():
            z0 = torch.einsum("nbtd,ndi->nbti", x_gate, w_sh) * inv_sqrt_d
            zh0 = torch.einsum("nbtd,ndh->nbth", x_gate, w_hd) * inv_sqrt_d
            a0 = _marshal_a(z0, zh0, b_op)
            init_a_means.extend(a0.mean(dim=(1, 2, 3)).cpu().tolist())
            init_a_stds.extend(a0.std(dim=(1, 2, 3), correction=1).cpu().tolist())

        for _ in range(5):
            opt_i.zero_grad(set_to_none=True)
            z_s = torch.einsum("nbtd,ndi->nbti", x_gate, w_sh) * inv_sqrt_d
            z_h = torch.einsum("nbtd,ndh->nbth", x_gate, w_hd) * inv_sqrt_d
            a_t = _marshal_a(z_s, z_h, b_op)
            loss_vec = ((a_t - (0.50 + proj_tgt)) ** 2).mean(dim=(1, 2, 3))
            loss_vec.sum().backward()
            opt_i.step()

        with torch.no_grad():
            z_s = torch.einsum("nbtd,ndi->nbti", x_gate, w_sh) * inv_sqrt_d
            z_h = torch.einsum("nbtd,ndh->nbth", x_gate, w_hd) * inv_sqrt_d
            a_end = _marshal_a(z_s, z_h, b_op).mean(dim=(1, 2, 3))
            locked_low += int((a_end < 0.02).sum().item())
            locked_high += int((a_end > 0.95).sum().item())
            step5_a_means.extend(a_end.cpu().tolist())

    init_mean = float(np.mean(init_a_means))
    init_std = float(np.mean(init_a_stds))
    sweep_pass = (
        (locked_low == 0)
        and (locked_high == 0)
        and (0.25 <= init_mean <= 0.75)
        and (init_std >= 0.20)
    )
    return {
        "passed": bool(all_step0_ok and width_pass and sweep_pass),
        "dual_gpu_kernel_parity": kernel_parity,
        "grads_step0_ok": bool(all_step0_ok),
        "grads_step0_dualspeed": grad_512_ds,
        "grads_step0_standard": grad_512_std,
        "width_pass": bool(width_pass),
        "sweep_pass": bool(sweep_pass),
        "by_tier": width_ds["by_tier"],
        "spreads_pct": width_ds["spreads_pct"],
        "saturated_heads_total": int(width_ds["saturated_heads_total"] + width_std["saturated_heads_total"]),
        "dualspeed_width": width_ds,
        "standard_width": width_std,
        "init_sweep_1000": {
            "n_inits": 1000,
            "locked_low_lt_0_02": int(locked_low),
            "locked_high_gt_0_95": int(locked_high),
            "init_a_mean": init_mean,
            "init_a_std": init_std,
            "init_a_amin": _smallest(init_a_means),
            "init_a_amax": _largest(init_a_means),
            "step5_a_amin": _smallest(step5_a_means),
            "step5_a_amax": _largest(step5_a_means),
        },
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def _set_model_fused_mode(mod: IMMDualSpeedV137_1Model, fused: bool) -> None:
    for lyr in mod.layers:
        assert isinstance(lyr, IMMDualSpeedSingleKernelLayerV137_1)
        lyr.use_fused_preproj_and_4bank = bool(fused)


def _time_32k_forward(
    mod: torch.nn.Module,
    inp: torch.Tensor,
    dev: torch.device,
    n_warmup: int = 4,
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


def _time_t512_train_step(
    mod: IMMDualSpeedV137_1Model,
    inp: torch.Tensor,
    tgt: torch.Tensor,
    dev: torch.device,
    aux_w_l0: float,
    aux_w_l1: float,
    n_warmup: int = 3,
    n_iters: int = 6,
) -> dict[str, Any]:
    mod.train()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    try:
        for _ in range(n_warmup):
            mod.zero_grad(set_to_none=True)
            lg = mod.forward_babilong(inp, eager_reference=False, compute_lm_loss=False)
            loss = (
                F.cross_entropy(lg, tgt)
                + compute_aux_mse_v137_1(mod, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
                + compute_beta_sparsity_loss_v137_1(mod)
            )
            loss.backward()
        mod.zero_grad(set_to_none=True)
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            mod.zero_grad(set_to_none=True)
            lg = mod.forward_babilong(inp, eager_reference=False, compute_lm_loss=False)
            loss = (
                F.cross_entropy(lg, tgt)
                + compute_aux_mse_v137_1(mod, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
                + compute_beta_sparsity_loss_v137_1(mod)
            )
            loss.backward()
        torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / float(n_iters)
        vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
        mod.zero_grad(set_to_none=True)
        return {"oom": False, "ms_per_step": float(elapsed_ms), "peak_vram_mib": vram_mib}
    except torch.cuda.OutOfMemoryError:
        mod.zero_grad(set_to_none=True)
        torch.cuda.synchronize(dev)
        vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2))
        torch.cuda.empty_cache()
        return {"oom": True, "ms_per_step": None, "peak_vram_mib": vram_mib}


def _check_fused_vs_unfused_train_parity(
    mod: IMMDualSpeedV137_1Model,
    inp: torch.Tensor,
    tgt: torch.Tensor,
    aux_w_l0: float,
    aux_w_l1: float,
) -> dict[str, Any]:
    """Compare Unfused (v1.36-equiv 5D + 16-HeadLinear) vs Fused (v1.37.1 0-5D + 1-GEMM) on identical weights."""
    mod.train()
    train_params = [(nm, p) for nm, p in mod.named_parameters() if p.requires_grad]
    p_list = [p for _, p in train_params]

    _set_model_fused_mode(mod, False)
    lg_u = mod.forward_babilong(inp, eager_reference=False, compute_lm_loss=False)
    loss_u = (
        F.cross_entropy(lg_u, tgt)
        + compute_aux_mse_v137_1(mod, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
        + compute_beta_sparsity_loss_v137_1(mod)
    )
    gr_u = torch.autograd.grad(loss_u, p_list, allow_unused=True)

    _set_model_fused_mode(mod, True)
    lg_f = mod.forward_babilong(inp, eager_reference=False, compute_lm_loss=False)
    loss_f = (
        F.cross_entropy(lg_f, tgt)
        + compute_aux_mse_v137_1(mod, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
        + compute_beta_sparsity_loss_v137_1(mod)
    )
    gr_f = torch.autograd.grad(loss_f, p_list, allow_unused=True)

    with torch.no_grad():
        max_fwd_diff = float((lg_f - lg_u).abs().amax().item())
        worst_rel = 0.0
        min_cos = 1.0
        worst_abs_small = 0.0
        worst_param = ""
        for (nm, _), g_ref, g_got in zip(train_params, gr_u, gr_f):
            assert (g_ref is None) == (g_got is None), f"Grad presence mismatch on {nm}"
            if g_ref is None or g_got is None:
                continue
            assert bool(torch.isfinite(g_got).all()), f"Non-finite fused grad on {nm}"
            abs_d, rel_n, cos, rn = _grad_metrics(g_ref, g_got)
            if cos < min_cos:
                min_cos = cos
            if rn >= 1e-3:
                if rel_n > worst_rel:
                    worst_rel = rel_n
                    worst_param = nm
            else:
                if abs_d > worst_abs_small:
                    worst_abs_small = abs_d
                assert abs_d <= 1e-5, f"Near-zero grad diff {abs_d} > 1e-5 on {nm}"

    mod.zero_grad(set_to_none=True)
    return {
        "max_fwd_diff_vs_unfused": float(max_fwd_diff),
        "max_grad_rel_diff_vs_unfused": float(worst_rel),
        "min_grad_cos_vs_unfused": float(min_cos),
        "max_near_zero_grad_abs_diff": float(worst_abs_small),
        "worst_grad_param": worst_param,
        "parity_ok": bool(max_fwd_diff <= 1e-5 and worst_rel <= 5e-5 and min_cos >= 0.9999999),
    }


def _count_fused_layer_5d_tensors(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Assert all_5d_step_tensors_count == 0 during IMMDualSpeedSingleKernelLayerV137_1.forward (fused only)."""
    total_5d = 0
    by_tier: dict[str, Any] = {}
    for tier_n in ("S_250k", "M_1M", "L_4M", "XL_10M"):
        d_mod = int(gates["tiers"][tier_n]["d_model"])
        mod = build_v137_1_model(
            "IMM-DualSpeed",
            tier_n,
            gates,
            device=dev,
            task="babilong",
            block_size_override=int(gates.get("block_size", 16)),
        )
        assert isinstance(mod, IMMDualSpeedV137_1Model)
        _set_model_fused_mode(mod, True)
        b_sz, t_blk = 2, 8
        gen = torch.Generator(device=dev).manual_seed(13703)
        h_blk = torch.randn(b_sz, t_blk, d_mod, device=dev, generator=gen)
        vb = torch.ones(b_sz, t_blk, dtype=torch.bool, device=dev)

        eval_5d: list[tuple[str, list[int]]] = []
        train_5d: list[tuple[str, list[int]]] = []

        class _StrictZero5DMonitor(TorchDispatchMode):
            def __init__(self, sink: list[tuple[str, list[int]]]) -> None:
                super().__init__()
                self.sink = sink

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                if isinstance(out, torch.Tensor) and out.dim() >= 5:
                    self.sink.append((str(func), list(out.shape)))
                elif isinstance(out, (tuple, list)):
                    for item in out:
                        if isinstance(item, torch.Tensor) and item.dim() >= 5:
                            self.sink.append((str(func), list(item.shape)))
                return out

        mod.eval()
        with torch.no_grad():
            with _StrictZero5DMonitor(eval_5d):
                h_cur = h_blk
                for lyr in mod.layers:
                    h_cur, _ = lyr(h_cur, vb)
        mod.train()
        h_tr = h_blk.clone().requires_grad_(True)
        with _StrictZero5DMonitor(train_5d):
            h_cur = h_tr
            for lyr in mod.layers:
                h_cur, _ = lyr(h_cur, vb)

        cnt_t = len(eval_5d) + len(train_5d)
        total_5d += cnt_t
        by_tier[tier_n] = {
            "eval_5d_count": len(eval_5d),
            "train_5d_count": len(train_5d),
            "eval_5d_ops": eval_5d,
            "train_5d_ops": train_5d,
        }
        del mod, h_blk, h_tr, h_cur
        torch.cuda.empty_cache()

    return {
        "all_5d_step_tensors_count": int(total_5d),
        "passed": bool(total_5d == 0),
        "by_tier": by_tier,
    }


def _benchmark_ab_vs_unfused(gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    """Benchmark Unfused (v1.36-equiv 5D + 16-HeadLinear) vs Fused (v1.37.1 0-5D + 1-GEMM) on identical weights."""
    bs = int(gates.get("block_size", 16))
    aux_w_l0 = float(gates.get("aux_mse_weight_L0", 0.15))
    aux_w_l1 = float(gates.get("aux_mse_weight_L1", 0.0))
    t_tok = 32768
    inp_b1 = torch.randint(4, 2000, (1, t_tok), device=dev, dtype=torch.int64)
    inp_b4 = torch.randint(4, 2000, (4, t_tok), device=dev, dtype=torch.int64)
    inp_tr = torch.randint(4, 2000, (64, 512), device=dev, dtype=torch.int64)
    tgt_tr = torch.randint(0, 6, (64,), device=dev, dtype=torch.int64)

    by_tier: dict[str, Any] = {}
    worst_fwd = 0.0
    worst_grad = 0.0
    min_grad_cos = 1.0
    all_ok = True

    for tier_n in ("S_250k", "M_1M", "L_4M", "XL_10M"):
        mod = build_v137_1_model("IMM-DualSpeed", tier_n, gates, device=dev, task="babilong", block_size_override=bs)
        assert isinstance(mod, IMMDualSpeedV137_1Model)

        _set_model_fused_mode(mod, False)
        u_b1 = _time_32k_forward(mod, inp_b1, dev)
        u_b4 = _time_32k_forward(mod, inp_b4, dev)
        _set_model_fused_mode(mod, True)
        f_b1 = _time_32k_forward(mod, inp_b1, dev)
        f_b4 = _time_32k_forward(mod, inp_b4, dev)

        parity = _check_fused_vs_unfused_train_parity(mod, inp_tr, tgt_tr, aux_w_l0, aux_w_l1)
        _set_model_fused_mode(mod, False)
        u_tr = _time_t512_train_step(mod, inp_tr, tgt_tr, dev, aux_w_l0, aux_w_l1)
        _set_model_fused_mode(mod, True)
        f_tr = _time_t512_train_step(mod, inp_tr, tgt_tr, dev, aux_w_l0, aux_w_l1)

        def _inf_summary(u_r: dict[str, Any], f_r: dict[str, Any]) -> dict[str, Any]:
            if u_r["oom"] or f_r["oom"] or u_r["ms_per_query"] is None or f_r["ms_per_query"] is None:
                return {
                    "oom": True,
                    "unfused_ms_per_q": u_r["ms_per_query"],
                    "fused_ms_per_q": f_r["ms_per_query"],
                    "speedup_x": None,
                    "pct_latency_reduction": None,
                    "unfused_peak_vram_mib": u_r["peak_vram_mib"],
                    "fused_peak_vram_mib": f_r["peak_vram_mib"],
                }
            u_ms = float(u_r["ms_per_query"])
            f_ms = float(f_r["ms_per_query"])
            return {
                "oom": False,
                "unfused_ms_per_q": u_ms,
                "fused_ms_per_q": f_ms,
                "speedup_x": float(u_ms / f_ms),
                "pct_latency_reduction": float((u_ms - f_ms) / u_ms * 100.0),
                "unfused_peak_vram_mib": float(u_r["peak_vram_mib"]),
                "fused_peak_vram_mib": float(f_r["peak_vram_mib"]),
            }

        b1_sum = _inf_summary(u_b1, f_b1)
        b4_sum = _inf_summary(u_b4, f_b4)
        if u_tr["oom"] or f_tr["oom"] or u_tr["ms_per_step"] is None or f_tr["ms_per_step"] is None:
            tr_sum = {
                "oom": True,
                "unfused_train_ms_per_step": u_tr["ms_per_step"],
                "fused_train_ms_per_step": f_tr["ms_per_step"],
                "train_speedup_x": None,
                "pct_train_reduction": None,
                "unfused_peak_vram_mib": u_tr["peak_vram_mib"],
                "fused_peak_vram_mib": f_tr["peak_vram_mib"],
                **parity,
            }
        else:
            u_tm = float(u_tr["ms_per_step"])
            f_tm = float(f_tr["ms_per_step"])
            tr_sum = {
                "oom": False,
                "unfused_train_ms_per_step": u_tm,
                "fused_train_ms_per_step": f_tm,
                "train_speedup_x": float(u_tm / f_tm),
                "pct_train_reduction": float((u_tm - f_tm) / u_tm * 100.0),
                "unfused_peak_vram_mib": float(u_tr["peak_vram_mib"]),
                "fused_peak_vram_mib": float(f_tr["peak_vram_mib"]),
                **parity,
            }

        tier_ok = (
            (not b1_sum["oom"])
            and (not b4_sum["oom"])
            and (not tr_sum["oom"])
            and bool(parity["parity_ok"])
        )
        if not tier_ok:
            all_ok = False
        if parity["max_fwd_diff_vs_unfused"] > worst_fwd:
            worst_fwd = float(parity["max_fwd_diff_vs_unfused"])
        if parity["max_grad_rel_diff_vs_unfused"] > worst_grad:
            worst_grad = float(parity["max_grad_rel_diff_vs_unfused"])
        if parity["min_grad_cos_vs_unfused"] < min_grad_cos:
            min_grad_cos = float(parity["min_grad_cos_vs_unfused"])

        by_tier[tier_n] = {
            "B1_32k": b1_sum,
            "B4_32k": b4_sum,
            "train_t512_b64": tr_sum,
            "passed": bool(tier_ok),
        }
        del mod
        torch.cuda.empty_cache()

    del inp_b1, inp_b4, inp_tr, tgt_tr
    torch.cuda.empty_cache()
    return {
        "passed": bool(all_ok),
        "device": torch.cuda.get_device_name(dev),
        "max_fwd_diff_vs_unfused": float(worst_fwd),
        "max_grad_rel_diff_vs_unfused": float(worst_grad),
        "min_grad_cos_vs_unfused": float(min_grad_cos),
        "by_tier": by_tier,
    }


def run_probe3_parity_o1_and_32k(gates: dict[str, Any], dev_default: torch.device) -> dict[str, Any]:
    """Probe 3: 5-tier +-3% non_emb parity, AST clean, monotonic O(1)=2004*H*L (4008..32064 B), 0-5D dispatch, A/B vs unfused, future_peek==0.0, 32k latency."""
    t0 = time.perf_counter()
    configure_determinism(209)
    bs = int(gates.get("block_size", 16))
    ctrl_bs = int(gates.get("control_block_size", 32))

    ast_models = check_ast_zero_scaffold_v137_1_models()
    kernel_smem = get_kernel_smem_attrs_v137_1(dev_default)
    bwd_dyn_c16 = int(kernel_smem["bwd_dynamic_smem_c16"])
    assert bwd_dyn_c16 <= 49152, f"bwd_dyn_c16 SMEM {bwd_dyn_c16} > 49152"

    iso_params: dict[str, dict[str, Any]] = {}
    for tier_name, arms in (
        ("Core_88k", ("IMM-DualSpeed-Core", "IMM-Standard-Core", "J2-Ref", "GatedDeltaNetCoreSnapModel", "CausalTFRoPECoreSnapModel")),
        ("S_250k", ("IMM-DualSpeed", "IMM-Standard", "IMM-v123-Control", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("M_1M", ("IMM-DualSpeed", "IMM-Standard", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("L_4M", ("IMM-DualSpeed", "IMM-Standard", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
        ("XL_10M", ("IMM-DualSpeed", "IMM-Standard", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair")),
    ):
        iso_params[tier_name] = {}
        band = tuple(gates["tiers"][tier_name]["band"])
        for arm in arms:
            enf = arm != "IMM-v123-Control"
            m = build_v137_1_model(arm, tier_name, gates, device="cpu", task="babilong", enforce_band=enf)
            bd = assert_model_parity_v137_1(m, f"{tier_name}/{arm}", band if enf else None, 64, 32)
            iso_params[tier_name][arm] = bd

    o1_lengths = (64, 512, 2048, 8192, 32768)
    o1_by_tier: dict[str, list[int]] = {}
    byte_diffs: list[int] = []
    for tn in ("Core_88k", "S_250k", "M_1M", "L_4M", "XL_10M"):
        tcfg = gates["tiers"][tn]
        vals = [compute_o1_state_bytes_v137_1(int(tcfg["H_cab"]), int(tcfg.get("L_cab", 2))) for _ in o1_lengths]
        o1_by_tier[tn] = vals
        byte_diffs.append(_largest_int(vals) - _smallest_int(vals))
    byte_diff = _largest_int(byte_diffs)
    expected_o1 = {
        "Core_88k": 4008,
        "S_250k": 8016,
        "M_1M": 16032,
        "L_4M": 24048,
        "XL_10M": 32064,
    }
    for tn, exp_b in expected_o1.items():
        assert o1_by_tier[tn][0] == exp_b, f"{tn} O(1) expected {exp_b} B, got {o1_by_tier[tn][0]}"

    # Causality, repeat determinism, packed state_T roundtrip, and CUDA-vs-Eager parity (B<=2, T_blk<=32) on cuda:0
    seq_probe = torch.randint(4, 2000, (2, 32 * 16), device=dev_default, dtype=torch.int64)
    seq_mut = seq_probe.clone()
    seq_mut[:, 16 * 16 :] = torch.randint(4, 2000, (2, 16 * 16), device=dev_default, dtype=torch.int64)
    m_s = build_v137_1_model("IMM-DualSpeed", "S_250k", gates, device=dev_default, task="babilong", block_size_override=bs)
    assert isinstance(m_s, IMMDualSpeedV137_1Model)
    m_s.eval()
    with torch.no_grad():
        st1 = m_s.encode_prefix(seq_probe[:, : 16 * 16])
        st2 = m_s.encode_prefix(seq_mut[:, : 16 * 16])
        fp_max = float((st1["mu_slots"] - st2["mu_slots"]).abs().amax().item())
        assert "lam_utri" in st1 and int(st1["lam_utri"].shape[-1]) == 36
        assert "lam_slots" not in st1
        state_bytes_s250k = sum(
            st1[k].numel() * st1[k].element_size()
            for k in ("phi_ptr", "occ_slots", "k_mem", "v_mem", "el_slots", "mu_slots", "lam_utri")
        ) // 2
        assert state_bytes_s250k == 8016, f"Expected S_250k encode_prefix persistent bytes == 8016, got {state_bytes_s250k}"
        lg1 = m_s.forward_babilong(seq_probe)
        lg2 = m_s.forward_babilong(seq_probe)
        rep_diff = float((lg1 - lg2).abs().amax().item())
        lg_ea = m_s.forward_babilong(seq_probe, eager_reference=True)
        cu_ea_diff = float((lg1 - lg_ea).abs().mean().item())
    del m_s
    torch.cuda.empty_cache()

    # TorchDispatchMode 0-5D step tensor assertion on fused IMMDualSpeedSingleKernelLayerV137_1.forward
    zero_5d_audit = _count_fused_layer_5d_tensors(gates, dev_default)
    all_5d_step_tensors_count = int(zero_5d_audit["all_5d_step_tensors_count"])
    assert all_5d_step_tensors_count == 0, f"Expected 0 5D step tensors in fused forward, got {all_5d_step_tensors_count}"

    # Uncontended 32k throughput on cuda:0 (RTX 5070)
    t_tok = 32768
    torch.cuda.set_device(dev_default)
    inp_b1_0 = torch.randint(4, 2000, (1, t_tok), device=dev_default, dtype=torch.int64)
    inp_b4_0 = torch.randint(4, 2000, (4, t_tok), device=dev_default, dtype=torch.int64)
    timings_32k_cuda0: dict[str, Any] = {}
    any_oom_cuda0 = False
    for label, tier_n, arm_n, bs_u in (
        ("S250k_IMM-DualSpeed", "S_250k", "IMM-DualSpeed", bs),
        ("S250k_IMM-v123-Control", "S_250k", "IMM-v123-Control", ctrl_bs),
        ("M1M_IMM-DualSpeed", "M_1M", "IMM-DualSpeed", bs),
        ("L4M_IMM-DualSpeed", "L_4M", "IMM-DualSpeed", bs),
        ("L4M_GatedDeltaNet-Fair", "L_4M", "GatedDeltaNet-Fair", bs),
        ("L4M_CausalTF-RoPE-Fair", "L_4M", "CausalTF-RoPE-Fair", bs),
        ("XL10M_IMM-DualSpeed", "XL_10M", "IMM-DualSpeed", bs),
    ):
        mod = build_v137_1_model(
            arm_n, tier_n, gates, device=dev_default, task="babilong", block_size_override=bs_u, enforce_band=(arm_n != "IMM-v123-Control")
        )
        r_b1 = _time_32k_forward(mod, inp_b1_0, dev_default)
        r_b4 = _time_32k_forward(mod, inp_b4_0, dev_default)
        if r_b1["oom"] or r_b4["oom"]:
            any_oom_cuda0 = True
        timings_32k_cuda0[label] = {"B1": r_b1, "B4": r_b4, "block_size": int(bs_u), "L_blk": int(t_tok // bs_u)}
        del mod
        torch.cuda.empty_cache()
    del inp_b1_0, inp_b4_0
    torch.cuda.empty_cache()

    # Exact IEEE FP64 full-model ground-truth gate across S_250k..XL_10M (B=2, T_blk=32)
    fp64_by_tier = _fp64_full_model_attribution(gates, dev_default)
    fp64_ratio_max = _largest([v["fused_fp64_grad_ratio_vs_unfused"] for v in fp64_by_tier.values()])
    fp64_tier_ok = bool(fp64_ratio_max <= 1.15)

    # Upgrade 3: A/B Benchmark Unfused (v1.36-equiv 5D + 16-HeadLinear) vs Fused (v1.37.1 0-5D + 4-bank cabinet) on cuda:0
    latency_ab_vs_unfused = _benchmark_ab_vs_unfused(gates, dev_default)

    has_gpu1 = torch.cuda.device_count() >= 2
    gpu1_telem_before = _query_gpu_telemetry(1) if has_gpu1 else {"gpu1_free_mib": None, "gpu1_sm_clock_mhz": None}
    bench_dev = torch.device("cuda:1") if has_gpu1 else dev_default
    torch.cuda.set_device(bench_dev)
    torch.cuda.empty_cache()
    inp_b1_1 = torch.randint(4, 2000, (1, t_tok), device=bench_dev, dtype=torch.int64)
    inp_b4_1 = torch.randint(4, 2000, (4, t_tok), device=bench_dev, dtype=torch.int64)
    mod_l4m_1 = build_v137_1_model("IMM-DualSpeed", "L_4M", gates, device=bench_dev, task="babilong", block_size_override=bs)
    assert isinstance(mod_l4m_1, IMMDualSpeedV137_1Model)
    _set_model_fused_mode(mod_l4m_1, True)
    r1_b1 = _time_32k_forward(mod_l4m_1, inp_b1_1, bench_dev)
    r1_b4 = _time_32k_forward(mod_l4m_1, inp_b4_1, bench_dev)
    _set_model_fused_mode(mod_l4m_1, False)
    r1_u_b1 = _time_32k_forward(mod_l4m_1, inp_b1_1, bench_dev)
    r1_u_b4 = _time_32k_forward(mod_l4m_1, inp_b4_1, bench_dev)
    del mod_l4m_1, inp_b1_1, inp_b4_1
    torch.cuda.empty_cache()
    gpu1_telem_after = _query_gpu_telemetry(1) if has_gpu1 else {"gpu1_free_mib": None, "gpu1_sm_clock_mhz": None}
    torch.cuda.set_device(dev_default)

    l4m_b1_ms_q = r1_b1["ms_per_query"]
    l4m_b4_ms_q = r1_b4["ms_per_query"]
    r1_u_b1_ms_q = r1_u_b1["ms_per_query"]
    r1_u_b4_ms_q = r1_u_b4["ms_per_query"]
    rtx3060_b1_spd = float(r1_u_b1_ms_q / l4m_b1_ms_q) if (r1_u_b1_ms_q and l4m_b1_ms_q) else None
    rtx3060_b4_spd = float(r1_u_b4_ms_q / l4m_b4_ms_q) if (r1_u_b4_ms_q and l4m_b4_ms_q) else None
    cuda0_l4m = latency_ab_vs_unfused["by_tier"]["L_4M"]
    cuda0_xl10m = latency_ab_vs_unfused["by_tier"]["XL_10M"]
    speedup_ok = (
        (rtx3060_b1_spd is not None and rtx3060_b1_spd >= 1.10)
        and (rtx3060_b4_spd is not None and rtx3060_b4_spd >= 1.10)
        and (cuda0_l4m["B1_32k"]["speedup_x"] is not None and cuda0_l4m["B1_32k"]["speedup_x"] >= 1.10)
        and (cuda0_l4m["B4_32k"]["speedup_x"] is not None and cuda0_l4m["B4_32k"]["speedup_x"] >= 1.10)
        and (cuda0_xl10m["B1_32k"]["speedup_x"] is not None and cuda0_xl10m["B1_32k"]["speedup_x"] >= 1.10)
        and (cuda0_xl10m["B4_32k"]["speedup_x"] is not None and cuda0_xl10m["B4_32k"]["speedup_x"] >= 1.10)
    )
    any_oom_3060 = bool(r1_b1["oom"] or r1_b4["oom"])
    b1_max_ms_q = float(gates.get("rtx3060_l4m_32k_b1_max_ms_q", 140.0))
    b4_max_ms_q = float(gates.get("rtx3060_l4m_32k_b4_max_ms_q", 46.0))
    passed = (
        ast_models["passed"]
        and bwd_dyn_c16 <= 49152
        and byte_diff == 0
        and fp_max == 0.0
        and rep_diff == 0.0
        and cu_ea_diff <= 5e-4
        and all_5d_step_tensors_count == 0
        and fp64_tier_ok
        and bool(latency_ab_vs_unfused["passed"])
        and speedup_ok
        and (not any_oom_cuda0)
        and (not any_oom_3060)
        and (l4m_b1_ms_q is not None and l4m_b1_ms_q <= b1_max_ms_q)
        and (l4m_b4_ms_q is not None and l4m_b4_ms_q <= b4_max_ms_q)
    )
    return {
        "passed": bool(passed),
        "ast_models_1_37_1": ast_models,
        "kernel_smem": kernel_smem,
        "bwd_dyn_c16": bwd_dyn_c16,
        "iso_params": iso_params,
        "o1_bytes": {
            **{tn: int(o1_by_tier[tn][0]) for tn in o1_by_tier},
            "byte_diff": int(byte_diff),
        },
        "encode_prefix_state_bytes_s250k": int(state_bytes_s250k),
        "future_peek_max": fp_max,
        "repeat_diff": rep_diff,
        "cuda_vs_eager_mean_diff": cu_ea_diff,
        "all_5d_step_tensors_count": int(all_5d_step_tensors_count),
        "zero_5d_dispatch_audit": zero_5d_audit,
        "fp64_tier_parity": {
            "passed": bool(fp64_tier_ok),
            "max_fused_fp64_grad_ratio_vs_unfused": float(fp64_ratio_max),
            "by_tier": fp64_by_tier,
        },
        "latency_ab_vs_unfused": latency_ab_vs_unfused,
        "bench_device_rtx3060": torch.cuda.get_device_name(bench_dev),
        "rtx3060_l4m_32k": {
            "B1": r1_b1,
            "B4": r1_b4,
            "unfused_B1": r1_u_b1,
            "unfused_B4": r1_u_b4,
            "speedup_b1_x": rtx3060_b1_spd,
            "speedup_b4_x": rtx3060_b4_spd,
            "block_size": bs,
            "L_blk": int(t_tok // bs),
        },
        "gpu1_telemetry_before": gpu1_telem_before,
        "gpu1_telemetry_after": gpu1_telem_after,
        "cuda0_ref_device": torch.cuda.get_device_name(dev_default),
        "timings_32k_cuda0": timings_32k_cuda0,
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


def _run_probe4b_core(
    gates: dict[str, Any],
    dev: torch.device,
    s3_table: torch.Tensor,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    configure_determinism(209)
    aux_w_l0 = float(gates.get("aux_mse_weight_L0", gates.get("aux_mse_weight", 0.15)))
    aux_w_l1 = float(gates.get("aux_mse_weight_L1", 0.0))
    mc = build_v137_1_model("IMM-DualSpeed-Core", "Core_88k", gates, device=dev, enforce_band=True)
    assert isinstance(mc, IMMCoreV137_1Model)
    nb = assert_model_parity_v137_1(mc, "Core_88k_DualSpeed")["non_emb"]
    oc = build_mup_optimizer_v137_1(mc, lr_base=0.004, weight_decay=0.001)
    gc_tr = torch.Generator(device=dev).manual_seed(30501)
    gc_val = torch.Generator(device=dev).manual_seed(30502)
    vc_x, vc_rm, vc_y = _make_dense_s3_8hop_core_batch(256, dev, gc_val, s3_table, n_hops=8)
    best_c = 0.0
    steps_80_c = -1
    for stp in range(1, 501):
        mc.train()
        bx_c, rm_c, by_c = _make_dense_s3_8hop_core_batch(64, dev, gc_tr, s3_table, n_hops=8)
        oc.zero_grad(set_to_none=True)
        lg_c = mc.forward_stream(bx_c, rm_c, eager_reference=False, soft_routing=True)[:, :, :6]
        lc = (
            F.cross_entropy(lg_c.reshape(-1, 6), by_c.reshape(-1))
            + compute_aux_mse_v137_1(mc, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
            + compute_beta_sparsity_loss_v137_1(mc)
        )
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
    wall_s = float(time.perf_counter() - t0)
    del mc
    torch.cuda.empty_cache()
    band = tuple(gates["tiers"]["Core_88k"]["band"])
    in_band = int(band[0]) <= nb <= int(band[1])
    passed = (best_c > 0.80) and (steps_80_c > 0) and (wall_s <= 25.0)
    return {
        "passed": bool(passed),
        "L_cab": 2,
        "H_cab": 1,
        "non_emb": int(nb),
        "in_88k_3pct_band": bool(in_band),
        "best_val_acc": float(best_c),
        "steps_to_gt_80": int(steps_80_c),
        "wall_clock_s": wall_s,
    }


def run_probe4_unified_toys(
    gates: dict[str, Any],
    dev: torch.device,
    eager_reference: bool = False,
) -> dict[str, Any]:
    """Probe 4A Sparse 2-entity+50 distractor & 4B Dense 8-hop S_3 (tracked, non-blocking for stage1_unlocked)."""
    assert not eager_reference, "Probe 4A/4B must run purely on CUDA kernel (zero eager training)"
    assert dev.type == "cuda", f"CUDA required, got {dev}"
    t0_all = time.perf_counter()
    bs = int(gates.get("block_size", 16))
    aux_w_l0 = float(gates.get("aux_mse_weight_L0", gates.get("aux_mse_weight", 0.15)))
    aux_w_l1 = float(gates.get("aux_mse_weight_L1", 0.0))

    # 4A: Sparse 2-Entity + 50 distractors (IMM-DualSpeed)
    t0_a = time.perf_counter()
    configure_determinism(209)
    mod_a = build_v137_1_model("IMM-DualSpeed", "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
    assert isinstance(mod_a, IMMDualSpeedV137_1Model)
    opt_a = build_mup_optimizer_v137_1(mod_a, lr_base=0.0028, weight_decay=0.005)
    g_tr_a = torch.Generator(device=dev).manual_seed(30301)
    g_val_a = torch.Generator(device=dev).manual_seed(30302)
    val_x_a, val_y_a = _make_sparse_two_entity_50noise_batch(128, bs, dev, g_val_a, n_noise=50)

    best_acc_a = 0.0
    steps_95 = -1
    last_loss_a = 0.0
    for step in range(1, 241):
        mod_a.train()
        bx, by = _make_sparse_two_entity_50noise_batch(64, bs, dev, g_tr_a, n_noise=50)
        opt_a.zero_grad(set_to_none=True)
        lg = mod_a.forward_babilong(bx, eager_reference=False)
        loss = (
            F.cross_entropy(lg, by)
            + compute_aux_mse_v137_1(mod_a, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
            + compute_beta_sparsity_loss_v137_1(mod_a)
        )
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
        a_l0 = g_stats["a_by_layer"][0].mean(dim=1)
        a_l1 = g_stats["a_by_layer"][-1].mean(dim=1)
        vip_l1 = torch.sigmoid(g_stats["z_vip_by_layer"][-1]).mean(dim=1)
        rbar_l1 = g_stats["r_bar_by_layer"][-1].mean(dim=1)
        ent_idx = [0, 1, 27]
        dist_idx = [i for i in range(2, 53) if i != 27]
        a_sep_l0 = float(a_l0[:, ent_idx].mean().item() - a_l0[:, dist_idx].mean().item())
        a_sep_l1 = float(a_l1[:, ent_idx].mean().item() - a_l1[:, dist_idx].mean().item())
        vip_fact_l1 = float(vip_l1[:, ent_idx].mean().item())
        vip_dist_l1 = float(vip_l1[:, dist_idx].mean().item())
        bar_sink_fact_l1 = float(rbar_l1[:, ent_idx].mean().item())
        bar_sink_dist_l1 = float(rbar_l1[:, dist_idx].mean().item())
        sh_4a = _collect_slot_health_from_layers(
            [g_stats["r_write_by_layer"].cpu()],
            [g_stats["p_read_by_layer"].cpu()],
            [g_stats["K_mem_T_by_layer"].cpu()],
            [g_stats["valid_blk"].cpu()],
            a_t_list=[g_stats["a_by_layer"].cpu()],
        )
    wall_a = float(time.perf_counter() - t0_a)
    del mod_a
    torch.cuda.empty_cache()

    # 4B: Dense 8-hop non-Abelian S_3 on S_250k (IMM-DualSpeed)
    t0_b = time.perf_counter()
    configure_determinism(209)
    mod_b = build_v137_1_model("IMM-DualSpeed", "S_250k", gates, device=dev, task="babilong", block_size_override=bs)
    assert isinstance(mod_b, IMMDualSpeedV137_1Model)
    opt_b = build_mup_optimizer_v137_1(mod_b, lr_base=0.0055, weight_decay=0.001)
    s3_table = _build_s3_cayley_table(dev)
    g_tr_b = torch.Generator(device=dev).manual_seed(30401)
    g_val_b = torch.Generator(device=dev).manual_seed(30402)
    val_x_b, val_y_b = _make_dense_s3_8hop_batch(256, bs, dev, g_val_b, s3_table, n_hops=8)

    best_acc_b = 0.0
    steps_80_s = -1
    last_loss_b = 0.0
    for step in range(1, 401):
        mod_b.train()
        bx, by = _make_dense_s3_8hop_batch(96, bs, dev, g_tr_b, s3_table, n_hops=8)
        opt_b.zero_grad(set_to_none=True)
        h_blk, valid_blk, _ = mod_b.encode_blocks(bx)
        h_out, _, _ = mod_b._run_stack(h_blk, valid_blk, eager_reference=False)
        assert mod_b.bb_head is not None
        lg_seq = mod_b.bb_head(mod_b.ln_out(h_out))
        loss = (
            F.cross_entropy(lg_seq.reshape(-1, 6), by.reshape(-1))
            + compute_aux_mse_v137_1(mod_b, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
            + compute_beta_sparsity_loss_v137_1(mod_b)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod_b.parameters(), 1.0)
        opt_b.step()
        last_loss_b = float(loss.item())

        if step >= 150 and step % 15 == 0:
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

    core_cfg = _run_probe4b_core(gates, dev, s3_table)
    pass_a = (
        (best_acc_a > 0.95)
        and (steps_95 > 0)
        and (sh_4a["corpus_dead_slots_frac"] <= 0.125)
        and (bar_sink_dist_l1 > bar_sink_fact_l1)
        and (wall_a <= 25.0)
    )
    pass_b_s = (best_acc_b > 0.80) and (steps_80_s > 0) and (wall_b_s250k <= 25.0)
    pass_b_c = bool(core_cfg["passed"])

    return {
        "passed": bool(pass_a and pass_b_s and pass_b_c),
        "probe4a_sparse_two_entity": {
            "passed": bool(pass_a),
            "arm": "IMM-DualSpeed",
            "n_noise_blocks": 50,
            "aux_mse_weight_L0": aux_w_l0,
            "aux_mse_weight_L1": aux_w_l1,
            "best_val_acc": float(best_acc_a),
            "steps_to_gt_95": int(steps_95),
            "a_sep_L0": a_sep_l0,
            "a_sep_L1": a_sep_l1,
            "vip_score_fact_L1": vip_fact_l1,
            "vip_score_distractor_L1": vip_dist_l1,
            "bar_sink_share_fact_L1": bar_sink_fact_l1,
            "bar_sink_share_distractor_L1": bar_sink_dist_l1,
            "write_slot_entropy_norm": float(sh_4a["write_slot_entropy_norm"]),
            "corpus_dead_slots_frac": float(sh_4a["corpus_dead_slots_frac"]),
            "active_write_dead_slots_frac": float(sh_4a["active_write_dead_slots_frac"]),
            "per_trace_active_slots_mean": float(sh_4a["per_trace_active_slots_mean"]),
            "slot_health": sh_4a,
            "last_train_loss": float(last_loss_a),
            "wall_clock_s": wall_a,
        },
        "probe4b_dense_nonabelian": {
            "passed": bool(pass_b_s and pass_b_c),
            "arm": "IMM-DualSpeed",
            "n_hops": 8,
            "group": "S_3",
            "s_250k": {
                "passed": bool(pass_b_s),
                "best_val_acc": float(best_acc_b),
                "steps_to_gt_80": int(steps_80_s),
                "last_train_loss": float(last_loss_b),
                "wall_clock_s": wall_b_s250k,
            },
            "core_88k": core_cfg,
        },
        "wall_clock_s": float(time.perf_counter() - t0_all),
    }


def _eval_single_core_val(
    arm_name: str,
    suite: dict[str, dict[str, Any]],
    val_in: dict[str, dict[str, torch.Tensor]],
    seed: int,
    seed_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    core_mod = build_v137_1_model(arm_name, "Core_88k", gates, device=dev)
    assert isinstance(core_mod, IMMCoreV137_1Model)
    core_tr_log = _train_core_arm_137(
        core_mod, arm_name, suite, seed, seed_offset, gates, dev, smoke=False, collect_dynamics=True
    )
    core_mod.eval()
    val_outs = {
        sk: _eval_core_model(core_mod, arm_name, val_in[sk]["stream_tokens"], val_in[sk]["reset_mask"])
        for sk in ("S1", "S2", "S3", "S4")
    }
    val_sl = _val_slices_from_outs(suite, val_outs)
    core_val_comp = float(_composite_score(val_sl))
    val_logits_np = {sk: val_outs[sk]["logits"] for sk in ("S1", "S2", "S3", "S4")}
    core_diag = extract_core_diagnostics_v137_1(core_mod, suite, val_in, val_logits_np, dev)
    del core_mod
    torch.cuda.empty_cache()

    thr = float(gates.get("core_val_threshold", 0.345))
    return {
        "arm": arm_name,
        "passed": bool(core_val_comp >= thr),
        "seed": seed,
        "device": torch.cuda.get_device_name(dev),
        "val_only_zero_test_access": True,
        "val_composite": core_val_comp,
        "threshold": thr,
        "val_slices": val_sl,
        "dynamics_curve": core_tr_log.get("dynamics_curve", []),
        "slot_health": core_diag["slot_health"],
        "error_taxonomy": core_diag["error_taxonomy"],
        "gate_stats": core_diag["gate_stats"],
        "fire_marshal_telemetry": core_diag["fire_marshal_telemetry"],
        "train_log": {k: v for k, v in core_tr_log.items() if k != "dynamics_curve"},
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def _probe5a_standard_worker(args: tuple[dict[str, Any], int, str]) -> dict[str, Any]:
    gates, seed, dev_str = args
    for env_k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_k] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
    configure_determinism(seed)
    enforce_strict_fp32()
    dev1 = set_device(dev_str)
    suite = build_stress_suite(seed)
    val_in = {sk: prepare_stress_inputs(suite[sk]["val"], dev1) for sk in ("S1", "S2", "S3", "S4")}
    return _eval_single_core_val("IMM-Standard-Core", suite, val_in, seed, 1001, gates, dev1)


def run_probe5a_core_val(
    gates: dict[str, Any],
    dev: torch.device,
    eager_reference: bool = False,
) -> dict[str, Any]:
    """Probe 5a: seed=209 Core_88k VAL-ONLY for BOTH IMM-DualSpeed (cuda:0) & IMM-Standard (cuda:1 parallel)."""
    assert not eager_reference, "Probe 5a must run purely on CUDA kernel"
    assert dev.type == "cuda", f"CUDA required, got {dev}"
    t0 = time.perf_counter()
    seed = 209
    configure_determinism(seed)
    enforce_strict_fp32()

    suite = build_stress_suite(seed)
    val_in = {sk: prepare_stress_inputs(suite[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    if torch.cuda.device_count() >= 2:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as ex:
            fut = ex.submit(_probe5a_standard_worker, (gates, seed, "cuda:1"))
            ds_res = _eval_single_core_val("IMM-DualSpeed-Core", suite, val_in, seed, 1000, gates, dev)
            std_res = fut.result()
    else:
        ds_res = _eval_single_core_val("IMM-DualSpeed-Core", suite, val_in, seed, 1000, gates, dev)
        std_res = _eval_single_core_val("IMM-Standard-Core", suite, val_in, seed, 1001, gates, dev)

    return {
        "passed": bool(ds_res["passed"]),
        "seed": seed,
        "device": torch.cuda.get_device_name(dev),
        "val_only_zero_test_access": True,
        "val_composite": ds_res["val_composite"],
        "threshold": ds_res["threshold"],
        "dualspeed": ds_res,
        "standard": std_res,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def _eval_single_s250k_val(
    arm_name: str,
    ds: dict[str, Any],
    seed: int,
    arm_offset: int,
    gates: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    bs = int(gates.get("block_size", 16))
    bb_mod, bb_meta = _train_bb_model_core(
        arm_name, arm_name, "S_250k", bs, ds, seed, arm_offset, gates, dev, smoke=False, collect_dynamics=True
    )
    assert isinstance(bb_mod, IMMDualSpeedV137_1Model)
    bb_val_sh = ds["val_short_haystack"]
    bb_vsh_y = np.asarray([e.label for e in bb_val_sh], dtype=np.int64)
    vsh_lg = eval_neural_bb(bb_mod, bb_val_sh, dev, block_size=bs, batch_size=64)
    val_short_acc = float(nll_acc_from_logits(vsh_lg, bb_vsh_y)["acc"])

    bb_tr_labels = [e.label for e in ds["babilong"]["train"]]
    maj_cls = int(np.argmax(np.bincount(np.asarray(bb_tr_labels, dtype=np.int64), minlength=6)))
    diag = extract_babilong_diagnostics_v137_1(
        bb_mod, bb_val_sh, ds["room_token_patterns"], maj_cls, dev, block_size=bs, batch_size=64
    )
    del bb_mod
    torch.cuda.empty_cache()

    gs = diag["gate_stats"]
    sh = diag["slot_health"]
    et = diag["error_taxonomy"]
    a_dist_stack = float(gs["a_distractor_mean"])
    a_diff_stack = float(gs["a_diff"])
    a_dist_l1 = float(gs["a_dist_L1"])
    a_fact_l1 = float(gs["a_fact_L1"])
    a_diff_l1 = float(gs["a_diff_L1"])
    corpus_dead = float(sh["corpus_dead_slots_frac"])
    active_write_dead = float(sh["active_write_dead_slots_frac"])
    per_trace_active = float(sh["per_trace_active_slots_mean"])
    err_unwritten = float(et["err_unwritten_or_evicted_frac"])

    thr_acc = float(gates.get("bb_val_short_threshold", 0.485))
    max_dist_l1 = float(gates.get("a_dist_L1_max", 0.20))
    min_fact_l1 = float(gates.get("a_fact_L1_min", 0.25))
    min_diff_l1 = float(gates.get("a_diff_L1_min", 0.18))
    max_dead = float(gates.get("corpus_dead_slots_frac_max", 0.125))
    max_err_unwritten = float(gates.get("err_unwritten_or_evicted_frac_max", 0.50))

    bb_pass = (
        (val_short_acc >= thr_acc)
        and (a_fact_l1 >= min_fact_l1)
        and (a_dist_l1 <= max_dist_l1)
        and (a_diff_l1 >= min_diff_l1)
        and (corpus_dead <= max_dead)
        and (err_unwritten <= max_err_unwritten)
    )
    return {
        "arm": arm_name,
        "passed": bool(bb_pass),
        "seed": seed,
        "device": torch.cuda.get_device_name(dev),
        "val_only_zero_test_access": True,
        "val_short_acc": val_short_acc,
        "val_short_threshold": thr_acc,
        "a_dist_stack": a_dist_stack,
        "a_diff_stack": a_diff_stack,
        "a_dist_L1": a_dist_l1,
        "a_fact_L1": a_fact_l1,
        "a_diff_L1": a_diff_l1,
        "a_dist_L1_max": max_dist_l1,
        "a_fact_L1_min": min_fact_l1,
        "a_diff_L1_min": min_diff_l1,
        "mean_a_distractor": a_dist_stack,
        "a_diff_fact_minus_dist": a_diff_stack,
        "corpus_dead_slots_frac": corpus_dead,
        "active_write_dead_slots_frac": active_write_dead,
        "corpus_dead_slots_frac_max": max_dead,
        "err_unwritten_or_evicted_frac": err_unwritten,
        "err_unwritten_or_evicted_frac_max": max_err_unwritten,
        "per_trace_active_slots_mean": per_trace_active,
        "dynamics_curve": bb_meta.get("dynamics_curve", []),
        "slot_health": sh,
        "error_taxonomy": et,
        "gate_stats": gs,
        "fire_marshal_telemetry": diag["fire_marshal_telemetry"],
        "train_meta": {k: v for k, v in bb_meta.items() if k != "dynamics_curve"},
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def _probe5b_standard_worker(args: tuple[dict[str, Any], int, str]) -> dict[str, Any]:
    gates, seed, dev_str = args
    for env_k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_k] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
    configure_determinism(seed)
    enforce_strict_fp32()
    dev1 = set_device(dev_str)
    ds = load_v1_37_1_datasets(gates)
    return _eval_single_s250k_val("IMM-Standard", ds, seed, 15, gates, dev1)


def run_probe5b_s250k_val(
    gates: dict[str, Any],
    dev: torch.device,
    eager_reference: bool = False,
) -> dict[str, Any]:
    """Probe 5b: seed=209 S_250k BABILong VAL-ONLY for BOTH IMM-DualSpeed (cuda:0) & IMM-Standard (cuda:1 parallel)."""
    assert not eager_reference, "Probe 5b must run purely on CUDA kernel"
    assert dev.type == "cuda", f"CUDA required, got {dev}"
    t0 = time.perf_counter()
    seed = 209
    configure_determinism(seed)
    enforce_strict_fp32()

    ds = load_v1_37_1_datasets(gates)
    if torch.cuda.device_count() >= 2:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as ex:
            fut = ex.submit(_probe5b_standard_worker, (gates, seed, "cuda:1"))
            ds_res = _eval_single_s250k_val("IMM-DualSpeed", ds, seed, 10, gates, dev)
            std_res = fut.result()
    else:
        ds_res = _eval_single_s250k_val("IMM-DualSpeed", ds, seed, 10, gates, dev)
        std_res = _eval_single_s250k_val("IMM-Standard", ds, seed, 15, gates, dev)

    return {
        "passed": bool(ds_res["passed"]),
        "seed": seed,
        "device": torch.cuda.get_device_name(dev),
        "val_only_zero_test_access": True,
        "val_short_acc": ds_res["val_short_acc"],
        "a_dist_stack": ds_res["a_dist_stack"],
        "a_diff_stack": ds_res["a_diff_stack"],
        "a_dist_L1": ds_res["a_dist_L1"],
        "a_fact_L1": ds_res["a_fact_L1"],
        "a_diff_L1": ds_res["a_diff_L1"],
        "corpus_dead_slots_frac": ds_res["corpus_dead_slots_frac"],
        "active_write_dead_slots_frac": ds_res["active_write_dead_slots_frac"],
        "err_unwritten_or_evicted_frac": ds_res["err_unwritten_or_evicted_frac"],
        "dualspeed": ds_res,
        "standard": std_res,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def _gates_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


def append_revision_ledger(
    ledger_path: Path,
    probe_report: dict[str, Any],
    expected_rev: int,
    notes: str = "",
) -> dict[str, Any]:
    """Append-only revision ledger (rev_0, rev_1, rev_2 max; preserves pre_rev0_hyperparam_sha256)."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    cur_gates_sha = _gates_sha256()
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        revisions = list(ledger.get("revisions", []))
        pre_rev0_sha = str(ledger.get("pre_rev0_hyperparam_sha256", cur_gates_sha))
    else:
        revisions = []
        pre_rev0_sha = cur_gates_sha

    rev_idx = len(revisions)
    if rev_idx >= 3:
        raise RuntimeError("Stage-0 revision budget exhausted (max 3 revisions: rev_0, rev_1, rev_2)")
    if int(expected_rev) != rev_idx:
        raise RuntimeError(f"Expected --rev {rev_idx} (next slot in ledger), got --rev {expected_rev}")
    if rev_idx == 0 and pre_rev0_sha != cur_gates_sha:
        raise RuntimeError(
            f"gates.json mutated after pre_rev0_hyperparam_sha256 lock: {cur_gates_sha} != {pre_rev0_sha}"
        )

    infra_pass = bool(
        probe_report["probe1a_noop_persistence"]["passed"]
        and probe_report["probe1b_j2_a1_limit"]["passed"]
        and probe_report["probe2_mup_dual_gpu"]["passed"]
        and probe_report["probe3_parity_o1_and_32k"]["passed"]
    )
    unif_pass = bool(probe_report.get("unification_stage0_pass", False))
    scale_pass = bool(probe_report.get("scaling_stage0_pass", False))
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
    stage1_unlocked = bool(infra_pass and scale_pass and cum_gpu_s <= 900.0)
    funnel_decision = "STAGE1_UNLOCKED" if stage1_unlocked else "STAGE0_HARD_STOP"

    p5a = probe_report["probe5_val_only_benchmark"]["core_88k"]
    p5b = probe_report["probe5_val_only_benchmark"]["s_250k_babilong"]

    rev_entry = {
        "revision": f"rev_{rev_idx}",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hyperparam_sha256": cur_gates_sha,
        "infra_stage0_pass": infra_pass,
        "unification_stage0_pass": unif_pass,
        "scaling_stage0_pass": scale_pass,
        "all_probes_passed": all_passed,
        "stage1_unlocked": stage1_unlocked,
        "rev_gpu_wall_s": total_gpu_s,
        "cumulative_gpu_wall_s": cum_gpu_s,
        "probe_status": {
            "1A": probe_report["probe1a_noop_persistence"]["passed"],
            "1B": probe_report["probe1b_j2_a1_limit"]["passed"],
            "2": probe_report["probe2_mup_dual_gpu"]["passed"],
            "3": probe_report["probe3_parity_o1_and_32k"]["passed"],
            "4A": probe_report["probe4_unified_toys"]["probe4a_sparse_two_entity"]["passed"],
            "4B": probe_report["probe4_unified_toys"]["probe4b_dense_nonabelian"]["passed"],
            "5a": p5a["passed"],
            "5b": p5b["passed"],
        },
        "dualspeed_vs_standard": {
            "core_val_dualspeed": float(p5a["dualspeed"]["val_composite"]),
            "core_val_standard": float(p5a["standard"]["val_composite"]),
            "bb_vsh_dualspeed": float(p5b["dualspeed"]["val_short_acc"]),
            "bb_vsh_standard": float(p5b["standard"]["val_short_acc"]),
            "a_dist_stack_dualspeed": float(p5b["dualspeed"]["a_dist_stack"]),
            "a_diff_stack_dualspeed": float(p5b["dualspeed"]["a_diff_stack"]),
            "a_dist_L1_dualspeed": float(p5b["dualspeed"]["a_dist_L1"]),
            "a_fact_L1_dualspeed": float(p5b["dualspeed"]["a_fact_L1"]),
            "a_diff_L1_dualspeed": float(p5b["dualspeed"]["a_diff_L1"]),
            "a_dist_L1_standard": float(p5b["standard"]["a_dist_L1"]),
            "a_fact_L1_standard": float(p5b["standard"]["a_fact_L1"]),
            "a_diff_L1_standard": float(p5b["standard"]["a_diff_L1"]),
            "corpus_dead_slots_dualspeed": float(p5b["dualspeed"]["corpus_dead_slots_frac"]),
            "active_write_dead_slots_dualspeed": float(p5b["dualspeed"]["active_write_dead_slots_frac"]),
            "err_unwritten_dualspeed": float(p5b["dualspeed"]["err_unwritten_or_evicted_frac"]),
            "err_unwritten_standard": float(p5b["standard"]["err_unwritten_or_evicted_frac"]),
        },
        "notes": notes,
    }
    revisions.append(rev_entry)

    out_ledger = {
        "stage": "v1_37_1_stage0_revision_ledger",
        "max_revisions": 3,
        "max_gpu_wall_s": 900.0,
        "public_beat_claim": False,
        "is_general_model": False,
        "signed_by_model": _STAGE0_MODEL_SIGNATURE,
        "pre_rev0_hyperparam_sha256": pre_rev0_sha,
        "infra_stage0_pass": infra_pass,
        "unification_stage0_pass": unif_pass,
        "scaling_stage0_pass": scale_pass,
        "stage1_unlocked": stage1_unlocked,
        "funnel_decision": funnel_decision,
        "revisions": revisions,
    }
    ledger_path.write_text(json.dumps(out_ledger, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out_ledger


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 0 CUDA Probes 1A..5 for IMM v1.37.1 Fused 4-Bank Latency + 10M Scaling")
    p.add_argument("--rev", type=int, default=0, choices=(0, 1, 2))
    p.add_argument("--mode", default="all", choices=("all", "probe3", "probe5a", "probe5b"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--notes", default="")
    p.add_argument("--part3-json", default="/tmp/imm_1_37_1_p3.json")
    p.add_argument("--part5a-json", default="/tmp/imm_1_37_1_p5a.json")
    p.add_argument("--part5b-json", default="/tmp/imm_1_37_1_p5b.json")
    args = p.parse_args()

    gates = json.loads(GATES_PATH.read_text(encoding="utf-8"))
    dev = set_device(args.device)
    assert dev.type == "cuda", f"CUDA required, got {dev}"
    assert dev.index == 0, f"Training/math probes must run sequentially on cuda:0; got {dev}"

    if args.mode == "probe3":
        p3 = run_probe3_parity_o1_and_32k(gates, dev)
        Path(args.part3_json).write_text(json.dumps(p3, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return

    if args.mode == "probe5a":
        p5a = run_probe5a_core_val(gates, dev)
        Path(args.part5a_json).write_text(json.dumps(p5a, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return

    if args.mode == "probe5b":
        p5b = run_probe5b_s250k_val(gates, dev)
        Path(args.part5b_json).write_text(json.dumps(p5b, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return

    if DEFAULT_LEDGER_PATH.exists():
        cur_ledger = json.loads(DEFAULT_LEDGER_PATH.read_text(encoding="utf-8"))
        revs = cur_ledger.get("revisions", [])
        if len(revs) >= 3:
            raise RuntimeError("Stage-0 revision budget exhausted (3/3)")
        if len(revs) != int(args.rev):
            raise RuntimeError(f"Expected --rev {len(revs)}, got --rev {args.rev}")
        cum_s = float(revs[-1].get("cumulative_gpu_wall_s", 0.0)) if revs else 0.0
        if cum_s > 900.0:
            raise RuntimeError(f"Stage-0 GPU budget exhausted ({cum_s:.1f}s > 900s)")
    elif int(args.rev) != 0:
        raise RuntimeError(f"Expected --rev 0 for fresh ledger, got --rev {args.rev}")

    p1a = run_probe1a_noop_persistence(gates, dev)
    print(f"[1A] pass={p1a['passed']} zero={p1a['zero_max_drift']} leak={p1a['leak_max_drift']:.2e} eig={p1a['min_eig_lam']:.3f} fade16={p1a['fade16_decay']['min_decay']:.4f} pack_diff={p1a['pack_unpack_lam_max_diff']}", flush=True)

    p1b = run_probe1b_j2_a1_limit(gates, dev)
    print(f"[1B] pass={p1b['passed']} vhat={p1b['v_hat_seq_abs']:.2e} rel={p1b['max_rel_grad_err']:.2e} cos={p1b['min_grad_cos']:.8f}", flush=True)

    p2 = run_probe2_mup_dual_gpu(gates, dev)
    print(
        f"[2] pass={p2['passed']} init_a0={p2['init_sweep_1000']['init_a_mean']:.4f} std={p2['init_sweep_1000']['init_a_std']:.4f} ds_spread={_largest(p2['dualspeed_width']['spreads_pct'].values()):.2f}% std_spread={_largest(p2['standard_width']['spreads_pct'].values()):.2f}%",
        flush=True,
    )

    p3 = run_probe3_parity_o1_and_32k(gates, dev)
    ab_l4m = p3["latency_ab_vs_unfused"]["by_tier"]["L_4M"]
    print(
        f"[3] pass={p3['passed']} 5d_cnt={p3['all_5d_step_tensors_count']} core_o1={p3['o1_bytes']['Core_88k']}B l4m_o1={p3['o1_bytes']['L_4M']}B 3060_b1={p3['rtx3060_l4m_32k']['B1']['ms_per_query']:.2f}ms/q 3060_b4={p3['rtx3060_l4m_32k']['B4']['ms_per_query']:.2f}ms/q l4m_b4_spd={ab_l4m['B4_32k']['speedup_x']:.2f}x tr_spd={ab_l4m['train_t512_b64']['train_speedup_x']:.2f}x fp={p3['future_peek_max']}",
        flush=True,
    )

    p4 = run_probe4_unified_toys(gates, dev)
    p4a = p4["probe4a_sparse_two_entity"]
    p4b = p4["probe4b_dense_nonabelian"]
    print(
        f"[4A] pass={p4a['passed']} acc={p4a['best_val_acc']:.4f} dead={p4a['corpus_dead_slots_frac']:.3f} act_dead={p4a['active_write_dead_slots_frac']:.3f} rbar_dL1={p4a['bar_sink_share_distractor_L1']:.3f}>{p4a['bar_sink_share_fact_L1']:.3f} t={p4a['wall_clock_s']:.1f}s",
        flush=True,
    )
    print(
        f"[4B] pass={p4b['passed']} core={p4b['core_88k']['best_val_acc']:.4f}({p4b['core_88k']['wall_clock_s']:.1f}s) s250k={p4b['s_250k']['best_val_acc']:.4f}({p4b['s_250k']['wall_clock_s']:.1f}s)",
        flush=True,
    )

    p5a = run_probe5a_core_val(gates, dev)
    print(
        f"[5a] pass={p5a['passed']} DualSpeed={p5a['dualspeed']['val_composite']:.4f} Standard={p5a['standard']['val_composite']:.4f} t={p5a['wall_clock_s']:.1f}s",
        flush=True,
    )

    p5b = run_probe5b_s250k_val(gates, dev)
    print(
        f"[5b] pass={p5b['passed']} DualSpeed(vsh={p5b['dualspeed']['val_short_acc']:.4f} a_dist={p5b['dualspeed']['a_dist_stack']:.4f} a_diff={p5b['dualspeed']['a_diff_stack']:.4f} a_fact_L1={p5b['dualspeed']['a_fact_L1']:.4f} a_dist_L1={p5b['dualspeed']['a_dist_L1']:.4f} a_diff_L1={p5b['dualspeed']['a_diff_L1']:.4f} dead={p5b['dualspeed']['corpus_dead_slots_frac']:.4f} act_dead={p5b['dualspeed']['active_write_dead_slots_frac']:.4f} unwr={p5b['dualspeed']['err_unwritten_or_evicted_frac']:.4f}) Standard(vsh={p5b['standard']['val_short_acc']:.4f} a_dist_L1={p5b['standard']['a_dist_L1']:.4f} a_diff_L1={p5b['standard']['a_diff_L1']:.4f} unwr={p5b['standard']['err_unwritten_or_evicted_frac']:.4f}) t={p5b['wall_clock_s']:.1f}s",
        flush=True,
    )

    p5 = {
        "passed": bool(p5a["passed"] and p5b["passed"]),
        "seed": 209,
        "val_only_zero_test_access": True,
        "core_88k": p5a,
        "s_250k_babilong": p5b,
        "wall_clock_s": float(p5a["wall_clock_s"] + p5b["wall_clock_s"]),
    }
    infra_stage0_pass = bool(p1a["passed"] and p1b["passed"] and p2["passed"] and p3["passed"])
    unification_stage0_pass = bool(p4["passed"] and p5a["passed"])
    scaling_stage0_pass = bool(p5b["passed"])
    all_passed = bool(infra_stage0_pass and unification_stage0_pass and scaling_stage0_pass)

    report: dict[str, Any] = {
        "stage": "v1_37_1_stage0_napkin_probes",
        "val_only_zero_test_access": True,
        "zero_eager_training": True,
        "op2_absent": True,
        "shared_layer_unified": True,
        "public_beat_claim": False,
        "is_general_model": False,
        "signed_by_model": _STAGE0_MODEL_SIGNATURE,
        "infra_stage0_pass": infra_stage0_pass,
        "unification_stage0_pass": unification_stage0_pass,
        "scaling_stage0_pass": scaling_stage0_pass,
        "all_probes_passed": all_passed,
        "probe1a_noop_persistence": p1a,
        "probe1b_j2_a1_limit": p1b,
        "probe2_mup_dual_gpu": p2,
        "probe3_parity_o1_and_32k": p3,
        "probe4_unified_toys": p4,
        "probe5_val_only_benchmark": p5,
    }
    PUBLIC_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ledger = append_revision_ledger(DEFAULT_LEDGER_PATH, report, expected_rev=int(args.rev), notes=args.notes)
    report["stage1_unlocked"] = ledger["stage1_unlocked"]
    report["funnel_decision"] = ledger["funnel_decision"]
    report["revision"] = ledger["revisions"][-1]["revision"]
    DEFAULT_OUT_PATH.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[stage0] rev={report['revision']} infra={infra_stage0_pass} unif={unification_stage0_pass} scale={scaling_stage0_pass} unlocked={ledger['stage1_unlocked']} decision={ledger['funnel_decision']} cum={ledger['revisions'][-1]['cumulative_gpu_wall_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
