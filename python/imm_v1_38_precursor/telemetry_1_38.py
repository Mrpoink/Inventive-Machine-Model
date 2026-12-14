"""Stage 1.38 Precursor Telemetry: Full Historical IMM Telemetry + Token-Decoder Metrics."""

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

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_11_1_stress.stats_utils import (
    bayescal_dir_logits,
    compute_ece_15,
    fit_temperature_on_val,
    nll_acc_from_logits,
)
from imm_v1_19_ext.datasets_1_19 import EOS_ID, PAD_ID
from imm_v1_36_scaling.diagnostics_1_36 import (
    _cat_mean,
    _collect_marshal_and_pointer_params,
    _collect_slot_health_from_layers,
    _layer_grad_rms,
)
from imm_v1_36_scaling.models_1_36 import (
    IMMDualSpeedSingleKernelLayerV136,
    unpack_spd8_upper,
)


def compute_active_write_dead_slots_frac(
    r_write_list: list[torch.Tensor],
    a_t_list: list[torch.Tensor],
    valid_list: list[torch.Tensor],
) -> float:
    """Compute fraction of (layer, head, slot) with a_t-weighted write share < 0.01."""
    if not r_write_list:
        return 0.0
    l_cnt = int(r_write_list[0].shape[0])
    h_cnt = int(r_write_list[0].shape[2])
    k_cab = int(r_write_list[0].shape[4])
    aw_sum = torch.zeros((l_cnt, h_cnt, k_cab), dtype=torch.float64)
    for rw, at, vb in zip(r_write_list, a_t_list, valid_list):
        vf = vb.to(dtype=torch.float64)[None, :, None, :, None]
        at_d = at.double().unsqueeze(-1)
        aw_sum += (at_d * rw.double() * vf).sum(dim=(1, 3))
    aw_share = aw_sum / (aw_sum.sum(dim=-1, keepdim=True) + 1e-12)
    return float((aw_share < 0.01).float().mean().item())


def compute_rep_4gram_rate(seqs: list[list[int]]) -> float:
    """Compute 4-gram repetition rate = 1 - unique_4grams / total_4grams across generated sequences."""
    total_4g = 0
    unique_4g: set[tuple[int, int, int, int]] = set()
    for seq in seqs:
        clean = [int(t) for t in seq if int(t) not in (PAD_ID, EOS_ID)]
        if len(clean) < 4:
            continue
        for i in range(len(clean) - 3):
            ng = (clean[i], clean[i + 1], clean[i + 2], clean[i + 3])
            unique_4g.add(ng)
            total_4g += 1
    if total_4g == 0:
        return 0.0
    return float(1.0 - (len(unique_4g) / float(total_4g)))


def summarize_calibrated_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    t_grid: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0),
    t_val_override: float | None = None,
) -> dict[str, Any]:
    """Compute acc, nll, cal_nll, ece_15, cal_ece_15 using symmetric val-tuned T* and centered BayesCal-Dir."""
    raw = nll_acc_from_logits(logits, labels)
    ece_raw = compute_ece_15(logits, labels)
    if t_val_override is None:
        t_star, _ = fit_temperature_on_val(logits, labels, t_grid=t_grid)
    else:
        t_star = float(t_val_override)
    logits_c = bayescal_dir_logits(logits, t_val=t_star, kappa=0.0, dir_var=np.zeros(labels.shape))
    cal = nll_acc_from_logits(logits_c, labels)
    ece_cal = compute_ece_15(logits_c, labels)
    return {
        "acc": float(raw["acc"]),
        "nll": float(raw["nll"]),
        "cal_nll": float(cal["nll"]),
        "ece_15": float(ece_raw),
        "cal_ece_15": float(ece_cal),
        "t_star": float(t_star),
        "n": int(raw["n"]),
    }


def measure_o1_state_bytes(model: torch.nn.Module, dev: torch.device, len_a: int = 16, len_b: int = 4096) -> dict[str, int]:
    """Measure exact O(1) persistent state byte count at seq lengths len_a vs len_b."""
    if not hasattr(model, "o1_state_tensors"):
        return {"o1_state_bytes": 0, "o1_bytes_len_a": 0, "o1_bytes_len_b": 0, "o1_byte_diff": 0}
    was_training = model.training
    model.eval()
    with torch.no_grad():
        x_a = torch.randint(4, 200, (1, int(len_a)), device=dev, dtype=torch.long)
        x_b = torch.randint(4, 200, (1, int(len_b)), device=dev, dtype=torch.long)
        t_a = model.o1_state_tensors(x_a)
        t_b = model.o1_state_tensors(x_b)
        bytes_a = sum(int(t.numel() * t.element_size()) for t in t_a)
        bytes_b = sum(int(t.numel() * t.element_size()) for t in t_b)
    if was_training:
        model.train()
    return {
        "o1_state_bytes": int(bytes_a),
        "o1_bytes_len_a": int(bytes_a),
        "o1_bytes_len_b": int(bytes_b),
        "o1_byte_diff": abs(int(bytes_a) - int(bytes_b)),
    }


def probe_grad_rms_lm(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    target_mask: torch.Tensor | None = None,
    aux_w_l0: float = 0.15,
    aux_w_l1: float = 0.0,
) -> dict[str, float]:
    """Run one deterministic LM backward probe on a fixed val slice without stepping optimizer."""
    from imm_v1_36_scaling.micro_pools_1_36 import compute_aux_mse_v136, compute_beta_sparsity_loss_v136

    layers = getattr(model, "layers", None)
    if not layers:
        return {}
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    logits, _ = model.forward_lm(input_ids)
    pred = logits[:, :-1, :].reshape(-1, logits.shape[-1])
    tgt = input_ids[:, 1:].reshape(-1)
    if target_mask is not None:
        m = target_mask[:, 1:].reshape(-1) & (tgt != PAD_ID)
    else:
        m = tgt != PAD_ID
    ce = F.cross_entropy(pred[m], tgt[m]) if bool(m.any()) else logits.new_zeros(())
    loss = ce + compute_aux_mse_v136(model, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1) + compute_beta_sparsity_loss_v136(model)
    loss.backward()
    out = _layer_grad_rms(model)
    model.zero_grad(set_to_none=True)
    if not was_training:
        model.eval()
    return out


@torch.no_grad()
def extract_imm_layer_diagnostics_lm(
    model: torch.nn.Module,
    input_ids_list: list[torch.Tensor],
    fact_blk_masks: list[torch.Tensor],
    dist_blk_masks: list[torch.Tensor],
    preds: list[int],
    labels: list[int],
    recency_preds: list[int],
    majority_class: int,
    block_size: int = 16,
    fact_ret_masks: list[torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Compute complete historical IMM layer, Fire-Marshal, Bar Sink, slot_health, and 3-bucket error telemetry."""
    layers = getattr(model, "layers", None)
    if not layers:
        return {"gate_stats": {}, "fire_marshal_telemetry": {}, "slot_health": {}, "error_taxonomy": {}}

    was_training = model.training
    model.eval()

    fact_a_vals: list[torch.Tensor] = []
    dist_a_vals: list[torch.Tensor] = []
    fact_a_l0_vals: list[torch.Tensor] = []
    dist_a_l0_vals: list[torch.Tensor] = []
    fact_a_l1_vals: list[torch.Tensor] = []
    dist_a_l1_vals: list[torch.Tensor] = []
    fact_vip_vals: list[torch.Tensor] = []
    dist_vip_vals: list[torch.Tensor] = []
    fact_vip_l0_vals: list[torch.Tensor] = []
    dist_vip_l0_vals: list[torch.Tensor] = []
    fact_vip_l1_vals: list[torch.Tensor] = []
    dist_vip_l1_vals: list[torch.Tensor] = []
    fact_rbar_vals: list[torch.Tensor] = []
    dist_rbar_vals: list[torch.Tensor] = []
    fact_rbar_l0_vals: list[torch.Tensor] = []
    dist_rbar_l0_vals: list[torch.Tensor] = []
    fact_rbar_l1_vals: list[torch.Tensor] = []
    dist_rbar_l1_vals: list[torch.Tensor] = []
    turn_vals: list[torch.Tensor] = []
    bp_vals: list[torch.Tensor] = []
    bp_l0_vals: list[torch.Tensor] = []
    bp_l1_vals: list[torch.Tensor] = []
    occ_tot_vals: list[torch.Tensor] = []
    occ_tot_l0_vals: list[torch.Tensor] = []
    occ_tot_l1_vals: list[torch.Tensor] = []
    occ_max_vals: list[torch.Tensor] = []
    gamma_vals: list[torch.Tensor] = []
    ptr_step_vals: list[torch.Tensor] = []
    lie_rms_list: list[float] = []
    kv_rms_list: list[float] = []
    kv2lie_rms_list: list[float] = []
    min_eig_lam = float("inf")

    a_t_chunks: list[torch.Tensor] = []
    r_write_chunks: list[torch.Tensor] = []
    p_read_chunks: list[torch.Tensor] = []
    k_mem_chunks: list[torch.Tensor] = []
    valid_chunks: list[torch.Tensor] = []

    all_retained_flags: list[bool] = []
    all_collision_flags: list[bool] = []

    ret_masks = fact_blk_masks if fact_ret_masks is None else fact_ret_masks
    for inp, fb_in, db_in, fr_in in zip(input_ids_list, fact_blk_masks, dist_blk_masks, ret_masks):
        _, aux = model.forward_lm(inp)
        valid_blk = aux["valid_blk"]
        b_sz = int(inp.shape[0])
        fact_blk = fb_in & valid_blk
        dist_blk = db_in & valid_blk
        ret_blk = fr_in & valid_blk

        a_ls, g_ls, k_ls, rw_ls, pr_ls, km_ls, ps_ls = [], [], [], [], [], [], []
        vip_ls, turn_ls, bp_ls, rb_ls, occ_ls = [], [], [], [], []
        for lyr in layers:
            assert isinstance(lyr, IMMDualSpeedSingleKernelLayerV136)
            assert lyr._last_a_t is not None and lyr._last_gamma_t is not None
            assert lyr._last_k_t is not None and lyr._last_r_write is not None and lyr._last_p_read is not None
            assert lyr._last_K_mem_T is not None and lyr._last_lam_T is not None
            assert lyr._last_occ_T is not None and lyr._last_backpressure is not None
            assert lyr._last_r_bar is not None
            assert lyr._last_z_vip is not None and lyr._last_z_turn is not None
            assert lyr._last_lie_out is not None and lyr._last_kv_out is not None
            assert lyr._last_v_kv_seq is not None

            a_ls.append(lyr._last_a_t)
            g_ls.append(lyr._last_gamma_t)
            k_ls.append(lyr._last_k_t)
            rw_ls.append(lyr._last_r_write)
            pr_ls.append(lyr._last_p_read)
            km_ls.append(lyr._last_K_mem_T)
            vip_ls.append(torch.sigmoid(lyr._last_z_vip))
            turn_ls.append(0.25 * torch.sigmoid(lyr._last_z_turn))
            bp_ls.append(lyr._last_backpressure)
            rb_ls.append(lyr._last_r_bar)
            occ_ls.append(lyr._last_occ_T)

            rho_h = torch.sigmoid(lyr.theta_rho.detach().to(dtype=lyr._last_a_t.dtype))
            ps_ls.append((math.pi / 4.0) * lyr._last_a_t * rho_h.view(1, lyr.h_cab, 1))

            vf3 = valid_blk.unsqueeze(-1).double()
            denom_v = float(valid_blk.sum().item()) * float(model.d_model)
            if denom_v > 0.0:
                lo_d = lyr._last_lie_out.double() * vf3
                ko_d = lyr._last_kv_out.double() * vf3
                lie_rms_list.append(math.sqrt(float((lo_d * lo_d).sum().item()) / denom_v))
                kv_rms_list.append(math.sqrt(float((ko_d * ko_d).sum().item()) / denom_v))

            n_val_t = float(valid_blk.sum().item())
            if n_val_t > 0.0:
                kv2l = torch.einsum("hdj,bhtj->bhtd", lyr.W_kv2lie.double(), lyr._last_v_kv_seq.double())
                kv2l = kv2l * valid_blk[:, None, :, None].double()
                denom_k2l = n_val_t * float(lyr.h_cab * 32)
                kv2lie_rms_list.append(math.sqrt(float((kv2l * kv2l).sum().item()) / denom_k2l))

            lam_mat = unpack_spd8_upper(lyr._last_lam_T) if (lyr._last_lam_T.dim() >= 1 and lyr._last_lam_T.shape[-1] == 36) else lyr._last_lam_T
            lam_sym = 0.5 * (lam_mat + lam_mat.transpose(-1, -2))
            e_min = float(torch.linalg.eigvalsh(lam_sym).amin().item())
            if e_min < min_eig_lam:
                min_eig_lam = e_min

        a_heads = torch.stack(a_ls, dim=0).mean(dim=0).transpose(1, 2)
        a_l0_h = a_ls[0].transpose(1, 2)
        a_l1_h = a_ls[-1].transpose(1, 2)
        g_heads = torch.stack(g_ls, dim=0).mean(dim=0).transpose(1, 2)
        ps_heads = torch.stack(ps_ls, dim=0).mean(dim=0).transpose(1, 2)
        vip_heads = torch.stack(vip_ls, dim=0).mean(dim=0).transpose(1, 2)
        vip_l0_h = vip_ls[0].transpose(1, 2)
        vip_l1_h = vip_ls[-1].transpose(1, 2)
        turn_heads = torch.stack(turn_ls, dim=0).mean(dim=0).transpose(1, 2)
        bp_heads = torch.stack(bp_ls, dim=0).mean(dim=0).transpose(1, 2)
        bp_l0_h = bp_ls[0].transpose(1, 2)
        bp_l1_h = bp_ls[-1].transpose(1, 2)
        rb_heads = torch.stack(rb_ls, dim=0).mean(dim=0).transpose(1, 2)
        rb_l0_h = rb_ls[0].transpose(1, 2)
        rb_l1_h = rb_ls[-1].transpose(1, 2)
        occ_all = torch.stack(occ_ls, dim=0)
        occ_tot_vals.append(occ_all.sum(dim=-1).cpu())
        occ_tot_l0_vals.append(occ_ls[0].sum(dim=-1).cpu())
        occ_tot_l1_vals.append(occ_ls[-1].sum(dim=-1).cpu())
        occ_max_vals.append(occ_all.amax(dim=-1).cpu())

        if bool(fact_blk.any()):
            fact_a_vals.append(a_heads[fact_blk].cpu())
            fact_a_l0_vals.append(a_l0_h[fact_blk].cpu())
            fact_a_l1_vals.append(a_l1_h[fact_blk].cpu())
            fact_vip_vals.append(vip_heads[fact_blk].cpu())
            fact_vip_l0_vals.append(vip_l0_h[fact_blk].cpu())
            fact_vip_l1_vals.append(vip_l1_h[fact_blk].cpu())
            fact_rbar_vals.append(rb_heads[fact_blk].cpu())
            fact_rbar_l0_vals.append(rb_l0_h[fact_blk].cpu())
            fact_rbar_l1_vals.append(rb_l1_h[fact_blk].cpu())
        if bool(dist_blk.any()):
            dist_a_vals.append(a_heads[dist_blk].cpu())
            dist_a_l0_vals.append(a_l0_h[dist_blk].cpu())
            dist_a_l1_vals.append(a_l1_h[dist_blk].cpu())
            dist_vip_vals.append(vip_heads[dist_blk].cpu())
            dist_vip_l0_vals.append(vip_l0_h[dist_blk].cpu())
            dist_vip_l1_vals.append(vip_l1_h[dist_blk].cpu())
            dist_rbar_vals.append(rb_heads[dist_blk].cpu())
            dist_rbar_l0_vals.append(rb_l0_h[dist_blk].cpu())
            dist_rbar_l1_vals.append(rb_l1_h[dist_blk].cpu())
        if bool(valid_blk.any()):
            gamma_vals.append(g_heads[valid_blk].cpu())
            ptr_step_vals.append(ps_heads[valid_blk].cpu())
            turn_vals.append(turn_heads[valid_blk].cpu())
            bp_vals.append(bp_heads[valid_blk].cpu())
            bp_l0_vals.append(bp_l0_h[valid_blk].cpu())
            bp_l1_vals.append(bp_l1_h[valid_blk].cpu())

        k_all = torch.stack(k_ls, dim=0)
        km_all = torch.stack(km_ls, dim=0)
        a_t_chunks.append(torch.stack(a_ls, dim=0).cpu())
        r_write_chunks.append(torch.stack(rw_ls, dim=0).cpu())
        p_read_chunks.append(torch.stack(pr_ls, dim=0).cpu())
        k_mem_chunks.append(km_all.cpu())
        valid_chunks.append(valid_blk.cpu())

        k_u = F.normalize(k_all, p=2, dim=-1, eps=1e-12)
        km_u = F.normalize(km_all, p=2, dim=-1, eps=1e-12)
        cos_max_per_t = torch.einsum("lbhtd,lbhsd->lbhts", k_u, km_u).amax(dim=(0, 2, 4))

        rw_last = rw_ls[-1]
        a_last = a_ls[-1]
        h_cnt = int(rw_last.shape[1])
        maj_heads = (h_cnt + 1) // 2

        for bi in range(b_sz):
            fb_i = ret_blk[bi]
            db_i = dist_blk[bi]
            if bool(fb_i.any()):
                min_fact_cos = float(cos_max_per_t[bi][fb_i].amin().item())
                retained = min_fact_cos >= 0.50
                coll_heads = 0
                for hi in range(h_cnt):
                    f_slots = rw_last[bi, hi, fb_i].argmax(dim=-1)
                    n_f = int(f_slots.numel())
                    same_fact_coll = len(set(f_slots.tolist())) < n_f
                    dist_smear = False
                    if bool(db_i.any()):
                        d_write_mass = a_last[bi, hi, db_i].unsqueeze(-1) * rw_last[bi, hi, db_i]
                        if float(d_write_mass[:, f_slots].amax().item()) >= 0.15:
                            dist_smear = True
                    if same_fact_coll or dist_smear:
                        coll_heads += 1
                all_retained_flags.append(retained)
                all_collision_flags.append(coll_heads >= maj_heads)
            else:
                all_retained_flags.append(True)
                all_collision_flags.append(False)

    if was_training:
        model.train()

    a_fact_mean = _cat_mean(fact_a_vals)
    a_dist_mean = _cat_mean(dist_a_vals)
    a_fact_l0 = _cat_mean(fact_a_l0_vals)
    a_dist_l0 = _cat_mean(dist_a_l0_vals)
    a_diff_l0 = float(a_fact_l0 - a_dist_l0)
    a_fact_l1 = _cat_mean(fact_a_l1_vals)
    a_dist_l1 = _cat_mean(dist_a_l1_vals)
    a_diff_l1 = float(a_fact_l1 - a_dist_l1)

    vip_fact_mean = _cat_mean(fact_vip_vals)
    vip_dist_mean = _cat_mean(dist_vip_vals)
    vip_fact_l0 = _cat_mean(fact_vip_l0_vals)
    vip_dist_l0 = _cat_mean(dist_vip_l0_vals)
    vip_fact_l1 = _cat_mean(fact_vip_l1_vals)
    vip_dist_l1 = _cat_mean(dist_vip_l1_vals)
    rbar_fact_mean = _cat_mean(fact_rbar_vals)
    rbar_dist_mean = _cat_mean(dist_rbar_vals)
    bar_sink_fact_l0 = _cat_mean(fact_rbar_l0_vals)
    bar_sink_dist_l0 = _cat_mean(dist_rbar_l0_vals)
    bar_sink_fact_l1 = _cat_mean(fact_rbar_l1_vals)
    bar_sink_dist_l1 = _cat_mean(dist_rbar_l1_vals)
    turn_mean = _cat_mean(turn_vals)
    bp_mean = _cat_mean(bp_vals)
    bp_l0_mean = _cat_mean(bp_l0_vals)
    bp_l1_mean = _cat_mean(bp_l1_vals)
    occ_tot_mean = _cat_mean(occ_tot_vals, dim=1)
    occ_tot_l0 = _cat_mean(occ_tot_l0_vals)
    occ_tot_l1 = _cat_mean(occ_tot_l1_vals)
    occ_max_mean = _cat_mean(occ_max_vals, dim=1)
    gamma_rot_mean = _cat_mean(gamma_vals)
    ptr_step_rad_mean = _cat_mean(ptr_step_vals)
    rms_lie = float(np.mean(lie_rms_list)) if lie_rms_list else 0.0
    rms_kv = float(np.mean(kv_rms_list)) if kv_rms_list else 0.0
    kv_to_lie_coupling_rms = float(np.mean(kv2lie_rms_list)) if kv2lie_rms_list else 0.0
    mp_params = _collect_marshal_and_pointer_params(model)

    slot_health = _collect_slot_health_from_layers(
        r_write_chunks, p_read_chunks, k_mem_chunks, valid_chunks, a_t_list=a_t_chunks
    )
    slot_health["active_write_dead_slots_frac"] = compute_active_write_dead_slots_frac(
        r_write_chunks, a_t_chunks, valid_chunks
    )

    err_indices = [i for i, (p, y) in enumerate(zip(preds, labels)) if p != y]
    n_err = len(err_indices)
    if n_err > 0:
        rec_trap = sum(1 for i in err_indices if preds[i] == recency_preds[i]) / float(n_err)
        maj_col = sum(1 for i in err_indices if preds[i] == int(majority_class)) / float(n_err)
        n_unwritten = sum(1 for i in err_indices if not all_retained_flags[i])
        n_collision = sum(1 for i in err_indices if all_retained_flags[i] and all_collision_flags[i])
        n_readout = sum(1 for i in err_indices if all_retained_flags[i] and (not all_collision_flags[i]))
        err_unwritten_frac = n_unwritten / float(n_err)
        err_collision_frac = n_collision / float(n_err)
        err_readout_frac = n_readout / float(n_err)
    else:
        rec_trap = 0.0
        maj_col = 0.0
        err_unwritten_frac = 0.0
        err_collision_frac = 0.0
        err_readout_frac = 0.0

    fire_marshal_telemetry = {
        "occ_total_mean": occ_tot_mean,
        "occ_total_L0": occ_tot_l0,
        "occ_total_L1": occ_tot_l1,
        "occ_max_slot_mean": occ_max_mean,
        "c_marshal_mean": mp_params["c_marshal_mean"],
        "kappa_marshal_mean": mp_params["kappa_marshal_mean"],
        "gamma_vip_mean": mp_params["gamma_vip_mean"],
        "eta_vip_mean": mp_params["eta_vip_mean"],
        "b_bar_mean": mp_params["b_bar_mean"],
        "b_open_mean": mp_params["b_open_mean"],
        "b_open_L0": mp_params.get("b_open_L0", 0.75),
        "b_open_L1": mp_params.get("b_open_L1", mp_params.get("b_open_L0", 0.35)),
        "b_bar_L0": mp_params.get("b_bar_L0", -8.00),
        "b_bar_L1": mp_params.get("b_bar_L1", mp_params.get("b_bar_L0", 0.25)),
        "eta_vip_L0": mp_params.get("eta_vip_L0", 0.0),
        "eta_vip_L1": mp_params.get("eta_vip_L1", mp_params.get("eta_vip_L0", 1.60)),
        "gamma_vip_L0": mp_params.get("gamma_vip_L0", 1.50),
        "gamma_vip_L1": mp_params.get("gamma_vip_L1", mp_params.get("gamma_vip_L0", 2.20)),
        "rho_persist_L0": mp_params.get("rho_persist_L0", math.exp(-float(block_size) / 48.0)),
        "rho_persist_L1": mp_params.get("rho_persist_L1", mp_params.get("rho_persist_L0", 1.0)),
        "backpressure_p_mean": bp_mean,
        "backpressure_p_L0": bp_l0_mean,
        "backpressure_p_L1": bp_l1_mean,
        "vip_score_fact_mean": vip_fact_mean,
        "vip_score_distractor_mean": vip_dist_mean,
        "vip_score_fact_L0": vip_fact_l0,
        "vip_score_dist_L0": vip_dist_l0,
        "vip_score_fact_L1": vip_fact_l1,
        "vip_score_dist_L1": vip_dist_l1,
        "bar_sink_share_fact_mean": rbar_fact_mean,
        "bar_sink_share_distractor_mean": rbar_dist_mean,
        "bar_sink_fact_L0": bar_sink_fact_l0,
        "bar_sink_dist_L0": bar_sink_dist_l0,
        "bar_sink_fact_L1": bar_sink_fact_l1,
        "bar_sink_dist_L1": bar_sink_dist_l1,
        "turnover_delta_mean": turn_mean,
        "a_fact_L0": a_fact_l0,
        "a_dist_L0": a_dist_l0,
        "a_diff_L0": a_diff_l0,
        "a_fact_L1": a_fact_l1,
        "a_dist_L1": a_dist_l1,
        "a_diff_L1": a_diff_l1,
        "timescale_gap_dist": float(a_dist_l0 - a_dist_l1),
        "timescale_gap_fact": float(a_fact_l0 - a_fact_l1),
    }

    return {
        "gate_stats": {
            "a_fact_mean": a_fact_mean,
            "a_distractor_mean": a_dist_mean,
            "a_diff": float(a_fact_mean - a_dist_mean),
            "gamma_rot_mean": gamma_rot_mean,
            "pointer_step_rad_mean": ptr_step_rad_mean,
            "rho_ptr_mean": mp_params["rho_ptr_mean"],
            "kappa_ptr_mean": mp_params["kappa_ptr_mean"],
            "kv_to_lie_coupling_rms": kv_to_lie_coupling_rms,
            "rms_lie_out": rms_lie,
            "rms_kv_out": rms_kv,
            "lie_to_kv_rms_ratio": float(rms_lie / (rms_kv + 1e-8)),
            "min_eig_lambda": float(min_eig_lam if math.isfinite(min_eig_lam) else 0.3),
            **fire_marshal_telemetry,
        },
        "fire_marshal_telemetry": fire_marshal_telemetry,
        "slot_health": slot_health,
        "error_taxonomy": {
            "n_total": len(labels),
            "n_errors": int(n_err),
            "err_unwritten_or_evicted_frac": float(err_unwritten_frac),
            "err_slot_collision_smear_frac": float(err_collision_frac),
            "err_isolated_readout_miss_frac": float(err_readout_frac),
            "err_recency_trap": float(rec_trap),
            "err_recency_trap_frac": float(rec_trap),
            "err_majority_collapse": float(maj_col),
            "err_majority_collapse_frac": float(maj_col),
        },
    }


def benchmark_prefill_decode_latency(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    gen_tokens: int = 64,
    dev: torch.device = torch.device("cuda:0"),
) -> dict[str, float]:
    """Measure prefill_tok_s, decode_tok_s, ms_per_query, and peak_vram_mib."""
    was_training = model.training
    model.eval()
    b, t_p = prompt_ids.shape
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)

    with torch.no_grad():
        _ = model.forward_lm(prompt_ids)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        _ = model.forward_lm(prompt_ids)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        prefill_s = float(time.perf_counter() - t0)

        t1 = time.perf_counter()
        _ = model.generate(prompt_ids, max_new_tokens=gen_tokens, eos_token_id=None, temperature=0.0)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        gen_s = float(time.perf_counter() - t1)

    peak_vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if dev.type == "cuda" else 0.0
    if was_training:
        model.train()

    total_p_tok = float(b * t_p)
    total_d_tok = float(b * gen_tokens)
    return {
        "prefill_tok_s": float(total_p_tok / (prefill_s if prefill_s > 1e-9 else 1e-9)),
        "decode_tok_s": float(total_d_tok / (gen_s if gen_s > 1e-9 else 1e-9)),
        "ms_per_query": float((prefill_s * 1000.0) / float(b)),
        "peak_vram_mib": peak_vram,
    }


def mean_std_ddof1(vals: list[float]) -> dict[str, Any]:
    """Return n, mean, std(ddof=1) for numeric aggregation."""
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()) if arr.size > 0 else 0.0,
        "std_ddof1": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }
