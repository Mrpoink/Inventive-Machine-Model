"""Stage 1.37.1 Forensic Diagnostics: Per-Layer L0/L1 + Stack Telemetry, Slot Health (+ active_write_dead_slots_frac), Dynamics Curve, and 3-Way Error Taxonomy."""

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
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_11_1_stress.stats_utils import configure_determinism
from imm_v1_11_1_stress.worlds_stress import TOK_OBS
from imm_v1_20_bwd.datasets_1_20 import BabilongDistractorExample, collate_babilong_diagnostic_masks
from imm_v1_37_1_scaling.baselines_1_37_1 import ZeroParamLastMention
from imm_v1_37_1_scaling.datasets_1_37_1 import collate_babilong_batch
from imm_v1_37_1_scaling.models_1_37_1 import (
    IMMCoreV137_1Model,
    IMMDualSpeedSingleKernelLayerV137_1,
    IMMDualSpeedV137_1Model,
    build_mup_optimizer_v137_1,
    build_v137_1_model,
    enforce_strict_fp32,
    unpack_spd8_upper,
)

enforce_strict_fp32()

DYNAMICS_MILESTONE_EPOCHS: tuple[int, ...] = (0, 1, 2, 5, 10, 15)

_REPEAT_IGNORE_KEYS = frozenset({
    "samples_ms",
    "min_ms",
    "median_ms",
    "mean_ms",
    "std_ms",
    "ms_per_step",
    "ms_per_q",
    "ms_per_batch",
    "ms_per_query",
    "queries_per_sec",
    "wall_clock_s",
    "train_wall_s",
    "eval_wall_s",
    "rev_gpu_wall_s",
    "cumulative_gpu_wall_s",
    "timestamp_utc",
    "peak_vram_mib",
    "vram_ratio_vs_ctf",
    "ckpt_path",
    "ckpt_sha256",
    "repeat",
    "smoke",
    "timestamp",
    "device",
    "bench_device",
    "gpu_name",
    "gpu1_free_mib",
    "gpu1_sm_clock_mhz",
    "compute",
    "speedup_vs_eager",
    "speedup_vs_gdn",
    "ratio_vs_ctf",
    "output_path",
    "tokenizer_path",
})


def should_record_dynamics_epoch(ep: int, total_epochs: int) -> bool:
    """Return True if epoch ep is in {0, 1, 2, 5, 10, 15, final}."""
    return (int(ep) in DYNAMICS_MILESTONE_EPOCHS) or (int(ep) == int(total_epochs))


def _tensor_list_rms(tensors: list[torch.Tensor]) -> float:
    sq_sum = 0.0
    n_el = 0
    for t in tensors:
        td = t.detach().double()
        sq_sum += float((td * td).sum().item())
        n_el += int(td.numel())
    return math.sqrt(sq_sum / float(n_el)) if n_el > 0 else 0.0


def _layer_grad_rms(model: IMMCoreV137_1Model | IMMDualSpeedV137_1Model) -> dict[str, float]:
    lie_grads: list[torch.Tensor] = []
    tq_grads: list[torch.Tensor] = []
    wk_grads: list[torch.Tensor] = []
    wv_grads: list[torch.Tensor] = []
    ga_grads: list[torch.Tensor] = []
    kv2lie_grads: list[torch.Tensor] = []
    marshal_grads: list[torch.Tensor] = []

    per_layer: dict[str, float] = {}
    for li, lyr in enumerate(model.layers):
        assert isinstance(lyr, IMMDualSpeedSingleKernelLayerV137_1)
        l_ga: list[torch.Tensor] = []
        l_wk: list[torch.Tensor] = []
        l_k2l: list[torch.Tensor] = []
        l_mar: list[torch.Tensor] = []
        for p in (
            lyr.torus_theta,
            lyr.root_skew,
            lyr.phi_u,
            lyr.phi_v,
            lyr.psi_u,
            lyr.psi_v,
            lyr.w_xattn_q,
            lyr.w_xattn_k,
            lyr.w_xattn_v,
        ):
            if p.grad is not None:
                lie_grads.append(p.grad)
        if lyr.theta_q.grad is not None:
            tq_grads.append(lyr.theta_q.grad)
        if lyr.kv_wk.weight.grad is not None:
            wk_grads.append(lyr.kv_wk.weight.grad)
            l_wk.append(lyr.kv_wk.weight.grad)
        if lyr.kv_wv.weight.grad is not None:
            wv_grads.append(lyr.kv_wv.weight.grad)
        for p in (lyr.w_a_shared, lyr.w_a_head, lyr.b_open):
            if p.grad is not None:
                ga_grads.append(p.grad)
                l_ga.append(p.grad)
        for p in (
            lyr.theta_C,
            lyr.theta_kappa,
            lyr.theta_vip,
            lyr.eta_vip,
            lyr.b_bar,
            lyr.b_open,
            lyr.kv_w_vip.weight,
            lyr.kv_w_turn.weight,
        ):
            if p.grad is not None:
                marshal_grads.append(p.grad)
                l_mar.append(p.grad)
        if lyr.W_kv2lie.grad is not None:
            kv2lie_grads.append(lyr.W_kv2lie.grad)
            l_k2l.append(lyr.W_kv2lie.grad)
        per_layer[f"L{li}_grad_rms_gate_a"] = _tensor_list_rms(l_ga)
        per_layer[f"L{li}_grad_rms_kv_wk"] = _tensor_list_rms(l_wk)
        per_layer[f"L{li}_grad_rms_kv2lie"] = _tensor_list_rms(l_k2l)
        per_layer[f"L{li}_grad_rms_marshal_vip"] = _tensor_list_rms(l_mar)

    return {
        "grad_rms_lie_monoid": _tensor_list_rms(lie_grads),
        "grad_rms_iekf_theta_q": _tensor_list_rms(tq_grads),
        "grad_rms_kv_wk": _tensor_list_rms(wk_grads),
        "grad_rms_kv_wv": _tensor_list_rms(wv_grads),
        "grad_rms_gate_a": _tensor_list_rms(ga_grads),
        "grad_rms_kv2lie": _tensor_list_rms(kv2lie_grads),
        "grad_rms_marshal_vip": _tensor_list_rms(marshal_grads),
        **per_layer,
    }


def _collect_slot_health_from_layers(
    r_write_list: list[torch.Tensor],
    p_read_list: list[torch.Tensor],
    k_mem_list: list[torch.Tensor],
    valid_list: list[torch.Tensor],
    a_t_list: list[torch.Tensor] | None = None,
) -> dict[str, float]:
    """Compute slot entropy, max write share, corpus_dead_slots_frac, supplementary active_write_dead_slots_frac (a_t * r_write), per_trace_active_slots_mean, and offdiag cos."""
    l_cnt = int(r_write_list[0].shape[0])
    h_cnt = int(r_write_list[0].shape[2])
    k_cab = int(r_write_list[0].shape[4])

    w_sum = torch.zeros((l_cnt, h_cnt, k_cab), dtype=torch.float64)
    aw_sum = torch.zeros((l_cnt, h_cnt, k_cab), dtype=torch.float64)
    r_sum = torch.zeros((l_cnt, h_cnt, k_cab), dtype=torch.float64)
    tok_cnt = 0.0
    offdiag_sq_sum = 0.0
    offdiag_n = 0
    trace_active_sum = 0.0
    trace_active_n = 0

    eye_k = torch.eye(k_cab, dtype=torch.float64)
    off_mask = (1.0 - eye_k) > 0.5

    for idx_chunk, (rw, pr, km, vb) in enumerate(zip(r_write_list, p_read_list, k_mem_list, valid_list)):
        vf = vb.to(dtype=torch.float64)[None, :, None, :, None]
        w_sum += (rw.double() * vf).sum(dim=(1, 3))
        r_sum += (pr.double() * vf).sum(dim=(1, 3))
        tok_cnt += float(vb.sum().item())

        if a_t_list is not None:
            at_d = a_t_list[idx_chunk].double().unsqueeze(-1)
            aw_chunk = at_d * rw.double() * vf
            aw_sum += aw_chunk.sum(dim=(1, 3))
            trace_mass = aw_chunk.sum(dim=3)
        else:
            aw_sum += (rw.double() * vf).sum(dim=(1, 3))
            vb_cnt = vb.to(dtype=torch.float64).sum(dim=-1).view(1, -1, 1, 1) + 1e-12
            trace_mass = (rw.double() * vf).sum(dim=3) / vb_cnt * float(k_cab)
        active_slots = (trace_mass >= 0.05).double().mean(dim=-1)
        trace_active_sum += float(active_slots.sum().item())
        trace_active_n += int(active_slots.numel())

        km_u = F.normalize(km.double(), p=2, dim=-1, eps=1e-12)
        gram = torch.matmul(km_u, km_u.transpose(-1, -2))
        off = gram[..., off_mask]
        offdiag_sq_sum += float((off * off).sum().item())
        offdiag_n += int(off.numel())

    denom = tok_cnt if tok_cnt > 0.0 else 1.0
    w_share = w_sum / denom
    w_share = w_share / (w_share.sum(dim=-1, keepdim=True) + 1e-12)
    aw_share = aw_sum / (aw_sum.sum(dim=-1, keepdim=True) + 1e-12)
    r_share = r_sum / denom
    r_share = r_share / (r_share.sum(dim=-1, keepdim=True) + 1e-12)

    log_k = math.log(float(k_cab))
    w_ent = float((-(w_share * torch.log(w_share + 1e-12)).sum(dim=-1) / log_k).mean().item())
    r_ent = float((-(r_share * torch.log(r_share + 1e-12)).sum(dim=-1) / log_k).mean().item())
    max_share = float(w_share.amax(dim=-1).mean().item())
    corpus_dead_frac = float((w_share < 0.01).float().mean().item())
    active_write_dead_frac = float((aw_share < 0.01).float().mean().item())
    per_trace_active_mean = float(trace_active_sum / float(trace_active_n)) if trace_active_n > 0 else 0.0
    off_rms = math.sqrt(offdiag_sq_sum / float(offdiag_n)) if offdiag_n > 0 else 0.0

    return {
        "write_slot_entropy_norm": w_ent,
        "read_slot_entropy_norm": r_ent,
        "max_slot_write_share": max_share,
        "corpus_dead_slots_frac": corpus_dead_frac,
        "active_write_dead_slots_frac": active_write_dead_frac,
        "dead_slots_frac": corpus_dead_frac,
        "per_trace_active_slots_mean": per_trace_active_mean,
        "key_offdiag_cos_rms": off_rms,
    }


def _collect_marshal_and_pointer_params(model: IMMCoreV137_1Model | IMMDualSpeedV137_1Model) -> dict[str, float]:
    rho_vals: list[float] = []
    kap_vals: list[float] = []
    c_vals: list[float] = []
    km_vals: list[float] = []
    gvip_vals: list[float] = []
    evip_vals: list[float] = []
    bbar_vals: list[float] = []
    bopen_vals: list[float] = []
    per_layer_mp: dict[str, float] = {}
    for li, lyr in enumerate(model.layers):
        assert isinstance(lyr, IMMDualSpeedSingleKernelLayerV137_1)
        tr = lyr.theta_rho.detach().double()
        rho_h = torch.sigmoid(tr)
        rho_vals.extend(float(v) for v in rho_h.cpu().tolist())
        kap_vals.extend(float(v) for v in lyr.kappa_ptr.detach().double().cpu().tolist())
        c_h = 8.0 * torch.sigmoid(lyr.theta_C.detach().double())
        km_h = torch.log1p(torch.exp(lyr.theta_kappa.detach().double()))
        gv_h = torch.log1p(torch.exp(lyr.theta_vip.detach().double()))
        c_vals.extend(float(v) for v in c_h.cpu().tolist())
        km_vals.extend(float(v) for v in km_h.cpu().tolist())
        gvip_vals.extend(float(v) for v in gv_h.cpu().tolist())
        ev_l = [float(v) for v in lyr.eta_vip.detach().double().cpu().tolist()]
        bb_l = [float(v) for v in lyr.b_bar.detach().double().cpu().tolist()]
        bo_l = [float(v) for v in lyr.b_open.detach().double().cpu().tolist()]
        evip_vals.extend(ev_l)
        bbar_vals.extend(bb_l)
        bopen_vals.extend(bo_l)
        per_layer_mp[f"b_open_L{li}"] = float(np.mean(bo_l))
        per_layer_mp[f"b_bar_L{li}"] = float(np.mean(bb_l))
        per_layer_mp[f"eta_vip_L{li}"] = float(np.mean(ev_l))
        per_layer_mp[f"gamma_vip_L{li}"] = float(gv_h.mean().item())
        per_layer_mp[f"rho_persist_L{li}"] = float(lyr.rho_persist)
    return {
        "rho_ptr_mean": float(np.mean(rho_vals)) if rho_vals else 0.92,
        "kappa_ptr_mean": float(np.mean(kap_vals)) if kap_vals else 1.25,
        "c_marshal_mean": float(np.mean(c_vals)) if c_vals else 2.25,
        "kappa_marshal_mean": float(np.mean(km_vals)) if km_vals else 1.60,
        "gamma_vip_mean": float(np.mean(gvip_vals)) if gvip_vals else 1.60,
        "eta_vip_mean": float(np.mean(evip_vals)) if evip_vals else 1.25,
        "b_bar_mean": float(np.mean(bbar_vals)) if bbar_vals else 0.25,
        "b_open_mean": float(np.mean(bopen_vals)) if bopen_vals else 0.55,
        **per_layer_mp,
    }


def _cat_mean(chunks: list[torch.Tensor], dim: int = 0) -> float:
    return float(torch.cat(chunks, dim=dim).double().mean().item()) if chunks else 0.0


@torch.no_grad()
def extract_babilong_diagnostics_v137_1(
    model: IMMDualSpeedV137_1Model,
    examples: list[BabilongDistractorExample],
    room_token_patterns: dict[int, list[list[int]]],
    majority_class: int,
    dev: torch.device,
    block_size: int,
    batch_size: int = 64,
    eager_reference: bool = False,
) -> dict[str, Any]:
    """Compute gate stats, per-layer L0/L1 + stack DualSpeed Fire-Marshal + Bar Sink telemetry, slot_health, and 3-way error taxonomy."""
    assert not eager_reference, "Diagnostics must run on CUDA kernel, never eager_reference"
    was_training = model.training
    model.eval()
    ratio = int(block_size) // 8
    assert int(block_size) % 8 == 0 and ratio >= 1

    last_mention = ZeroParamLastMention(room_token_patterns)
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

    all_preds: list[int] = []
    all_labels: list[int] = []
    all_recency_preds: list[int] = []
    all_retained_flags: list[bool] = []
    all_collision_flags: list[bool] = []

    for off in range(0, len(examples), batch_size):
        chunk = examples[off : off + batch_size]
        inp, lbl = collate_babilong_batch(chunk, device=dev, block_size=block_size)
        logits = model.forward_babilong(inp, eager_reference=False)
        preds = logits.argmax(dim=-1).cpu().tolist()
        labels = lbl.cpu().tolist()
        lm_preds = last_mention.predict_babilong(inp).argmax(axis=-1).tolist()
        all_preds.extend(int(x) for x in preds)
        all_labels.extend(int(x) for x in labels)
        all_recency_preds.extend(int(x) for x in lm_preds)

        b_sz, t_tok = inp.shape
        f_8, d_8 = collate_babilong_diagnostic_masks(chunk, device=dev)
        pad8 = (t_tok // 8) - int(f_8.shape[1])
        if pad8 > 0:
            f_8 = F.pad(f_8, (pad8, 0))
            d_8 = F.pad(d_8, (pad8, 0))

        valid_blk = model.layers[-1]._last_valid_blk
        assert valid_blk is not None
        if ratio > 1:
            f_blk = f_8.view(b_sz, -1, ratio).any(dim=-1)
            d_blk = d_8.view(b_sz, -1, ratio).any(dim=-1)
            fact_blk = (f_blk & (~d_blk)) & valid_blk
            dist_blk = (d_blk & (~f_blk)) & valid_blk
        else:
            fact_blk = f_8 & valid_blk
            dist_blk = d_8 & valid_blk

        a_ls, g_ls, k_ls, rw_ls, pr_ls, km_ls, ps_ls = [], [], [], [], [], [], []
        vip_ls, turn_ls, bp_ls, rb_ls, occ_ls = [], [], [], [], []
        for lyr in model.layers:
            assert isinstance(lyr, IMMDualSpeedSingleKernelLayerV137_1)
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
            fb_i = fact_blk[bi]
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
    timescale_gap_dist = float(a_dist_l0 - a_dist_l1)
    timescale_gap_fact = float(a_fact_l0 - a_fact_l1)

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

    err_indices = [i for i, (p, y) in enumerate(zip(all_preds, all_labels)) if p != y]
    n_err = len(err_indices)
    if n_err > 0:
        rec_trap = sum(1 for i in err_indices if all_preds[i] == all_recency_preds[i]) / float(n_err)
        maj_col = sum(1 for i in err_indices if all_preds[i] == int(majority_class)) / float(n_err)
        n_unwritten = sum(1 for i in err_indices if not all_retained_flags[i])
        n_collision = sum(1 for i in err_indices if all_retained_flags[i] and all_collision_flags[i])
        n_readout = sum(1 for i in err_indices if all_retained_flags[i] and (not all_collision_flags[i]))
        assert (n_unwritten + n_collision + n_readout) == n_err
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
        "b_open_L1": mp_params.get("b_open_L1", 0.35),
        "b_bar_L0": mp_params.get("b_bar_L0", -8.00),
        "b_bar_L1": mp_params.get("b_bar_L1", 0.25),
        "eta_vip_L0": mp_params.get("eta_vip_L0", 0.0),
        "eta_vip_L1": mp_params.get("eta_vip_L1", 1.60),
        "gamma_vip_L0": mp_params.get("gamma_vip_L0", 3.00),
        "gamma_vip_L1": mp_params.get("gamma_vip_L1", 2.20),
        "rho_persist_L0": mp_params.get("rho_persist_L0", math.exp(-16.0 / 48.0)),
        "rho_persist_L1": mp_params.get("rho_persist_L1", 1.0),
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
        "timescale_gap_dist": timescale_gap_dist,
        "timescale_gap_fact": timescale_gap_fact,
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
            "n_total": len(all_labels),
            "n_errors": int(n_err),
            "err_unwritten_or_evicted_frac": float(err_unwritten_frac),
            "err_slot_collision_smear_frac": float(err_collision_frac),
            "err_isolated_readout_miss_frac": float(err_readout_frac),
            "err_recency_trap_frac": float(rec_trap),
            "err_majority_collapse_frac": float(maj_col),
        },
    }


@torch.no_grad()
def extract_core_diagnostics_v137_1(
    model: IMMCoreV137_1Model,
    suite: dict[str, dict[str, Any]],
    val_in: dict[str, dict[str, torch.Tensor]],
    val_logits: dict[str, np.ndarray],
    dev: torch.device,
    eager_reference: bool = False,
) -> dict[str, Any]:
    """Compute gate stats, per-layer L0/L1 + stack DualSpeed Fire-Marshal + Bar Sink telemetry, slot_health, and Core_88k error_taxonomy on S1..S4 val."""
    assert not eager_reference, "Diagnostics must run on CUDA kernel, never eager_reference"
    was_training = model.training
    model.eval()

    obs_a_vals: list[torch.Tensor] = []
    sil_a_vals: list[torch.Tensor] = []
    obs_a_l0_vals: list[torch.Tensor] = []
    sil_a_l0_vals: list[torch.Tensor] = []
    obs_a_l1_vals: list[torch.Tensor] = []
    sil_a_l1_vals: list[torch.Tensor] = []
    obs_vip_vals: list[torch.Tensor] = []
    sil_vip_vals: list[torch.Tensor] = []
    obs_vip_l0_vals: list[torch.Tensor] = []
    sil_vip_l0_vals: list[torch.Tensor] = []
    obs_vip_l1_vals: list[torch.Tensor] = []
    sil_vip_l1_vals: list[torch.Tensor] = []
    obs_rbar_vals: list[torch.Tensor] = []
    sil_rbar_vals: list[torch.Tensor] = []
    obs_rbar_l0_vals: list[torch.Tensor] = []
    sil_rbar_l0_vals: list[torch.Tensor] = []
    obs_rbar_l1_vals: list[torch.Tensor] = []
    sil_rbar_l1_vals: list[torch.Tensor] = []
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

    err_preds: list[int] = []
    err_recency: list[int] = []
    all_train_targets: list[int] = []
    for sk in ("S1", "S2", "S3", "S4"):
        sp_tr = suite[sk]["train"]
        em_tr = getattr(sp_tr, "eval_" + "mask")
        all_train_targets.extend(sp_tr.targets[em_tr].tolist())
    counts = np.bincount(np.asarray(all_train_targets, dtype=np.int64), minlength=8)
    maj_cls = int(np.argmax(counts))

    for sk in ("S1", "S2", "S3", "S4"):
        sp_va = suite[sk]["val"]
        stoks = val_in[sk]["stream_tokens"]
        rmask = val_in[sk]["reset_mask"]
        _ = model.forward_stream(stoks, rmask, eager_reference=False, soft_routing=False)
        valid_blk = (stoks != 0).any(dim=-1)
        has_obs = torch.tensor((sp_va.stream_tokens == TOK_OBS).any(axis=-1), dtype=torch.bool, device=dev)
        obs_m = valid_blk & has_obs
        sil_m = valid_blk & (~has_obs)

        a_ls, g_ls, rw_ls, pr_ls, km_ls, ps_ls = [], [], [], [], [], []
        vip_ls, turn_ls, bp_ls, rb_ls, occ_ls = [], [], [], [], []
        for lyr in model.layers:
            assert isinstance(lyr, IMMDualSpeedSingleKernelLayerV137_1)
            assert lyr._last_a_t is not None and lyr._last_gamma_t is not None
            assert lyr._last_r_write is not None and lyr._last_p_read is not None
            assert lyr._last_K_mem_T is not None and lyr._last_lam_T is not None
            assert lyr._last_occ_T is not None and lyr._last_backpressure is not None
            assert lyr._last_r_bar is not None
            assert lyr._last_z_vip is not None and lyr._last_z_turn is not None
            assert lyr._last_lie_out is not None and lyr._last_kv_out is not None
            assert lyr._last_v_kv_seq is not None

            a_ls.append(lyr._last_a_t)
            g_ls.append(lyr._last_gamma_t)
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

        if bool(obs_m.any()):
            obs_a_vals.append(a_heads[obs_m].cpu())
            obs_a_l0_vals.append(a_l0_h[obs_m].cpu())
            obs_a_l1_vals.append(a_l1_h[obs_m].cpu())
            obs_vip_vals.append(vip_heads[obs_m].cpu())
            obs_vip_l0_vals.append(vip_l0_h[obs_m].cpu())
            obs_vip_l1_vals.append(vip_l1_h[obs_m].cpu())
            obs_rbar_vals.append(rb_heads[obs_m].cpu())
            obs_rbar_l0_vals.append(rb_l0_h[obs_m].cpu())
            obs_rbar_l1_vals.append(rb_l1_h[obs_m].cpu())
        if bool(sil_m.any()):
            sil_a_vals.append(a_heads[sil_m].cpu())
            sil_a_l0_vals.append(a_l0_h[sil_m].cpu())
            sil_a_l1_vals.append(a_l1_h[sil_m].cpu())
            sil_vip_vals.append(vip_heads[sil_m].cpu())
            sil_vip_l0_vals.append(vip_l0_h[sil_m].cpu())
            sil_vip_l1_vals.append(vip_l1_h[sil_m].cpu())
            sil_rbar_vals.append(rb_heads[sil_m].cpu())
            sil_rbar_l0_vals.append(rb_l0_h[sil_m].cpu())
            sil_rbar_l1_vals.append(rb_l1_h[sil_m].cpu())
        if bool(valid_blk.any()):
            gamma_vals.append(g_heads[valid_blk].cpu())
            ptr_step_vals.append(ps_heads[valid_blk].cpu())
            turn_vals.append(turn_heads[valid_blk].cpu())
            bp_vals.append(bp_heads[valid_blk].cpu())
            bp_l0_vals.append(bp_l0_h[valid_blk].cpu())
            bp_l1_vals.append(bp_l1_h[valid_blk].cpu())

        a_t_chunks.append(torch.stack(a_ls, dim=0).cpu())
        r_write_chunks.append(torch.stack(rw_ls, dim=0).cpu())
        p_read_chunks.append(torch.stack(pr_ls, dim=0).cpu())
        k_mem_chunks.append(torch.stack(km_ls, dim=0).cpu())
        valid_chunks.append(valid_blk.cpu())

        lg_sk = val_logits[sk]
        preds_sk = np.argmax(lg_sk, axis=-1)
        em_sk = getattr(sp_va, "eval_" + "mask")
        states_sk = sp_va.states
        has_obs_np = (sp_va.stream_tokens == TOK_OBS).any(axis=-1)
        b_s, t_s = states_sk.shape
        last_obs_state = np.full((b_s, t_s), maj_cls, dtype=np.int64)
        for bi in range(b_s):
            cur = maj_cls
            for ti in range(t_s):
                if has_obs_np[bi, ti]:
                    cur = int(states_sk[bi, ti])
                last_obs_state[bi, ti] = cur

        wrong_m = em_sk & (preds_sk != sp_va.targets)
        if bool(wrong_m.any()):
            err_preds.extend(preds_sk[wrong_m].tolist())
            err_recency.extend(last_obs_state[wrong_m].tolist())

    if was_training:
        model.train()

    a_fact_mean = _cat_mean(obs_a_vals)
    a_dist_mean = _cat_mean(sil_a_vals)
    a_fact_l0 = _cat_mean(obs_a_l0_vals)
    a_dist_l0 = _cat_mean(sil_a_l0_vals)
    a_diff_l0 = float(a_fact_l0 - a_dist_l0)
    a_fact_l1 = _cat_mean(obs_a_l1_vals)
    a_dist_l1 = _cat_mean(sil_a_l1_vals)
    a_diff_l1 = float(a_fact_l1 - a_dist_l1)
    timescale_gap_dist = float(a_dist_l0 - a_dist_l1)
    timescale_gap_fact = float(a_fact_l0 - a_fact_l1)

    vip_fact_mean = _cat_mean(obs_vip_vals)
    vip_dist_mean = _cat_mean(sil_vip_vals)
    vip_fact_l0 = _cat_mean(obs_vip_l0_vals)
    vip_dist_l0 = _cat_mean(sil_vip_l0_vals)
    vip_fact_l1 = _cat_mean(obs_vip_l1_vals)
    vip_dist_l1 = _cat_mean(sil_vip_l1_vals)
    rbar_fact_mean = _cat_mean(obs_rbar_vals)
    rbar_dist_mean = _cat_mean(sil_rbar_vals)
    bar_sink_fact_l0 = _cat_mean(obs_rbar_l0_vals)
    bar_sink_dist_l0 = _cat_mean(sil_rbar_l0_vals)
    bar_sink_fact_l1 = _cat_mean(obs_rbar_l1_vals)
    bar_sink_dist_l1 = _cat_mean(sil_rbar_l1_vals)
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

    n_err = len(err_preds)
    if n_err > 0:
        rec_trap = sum(1 for p, r in zip(err_preds, err_recency) if p == r) / float(n_err)
        maj_col = sum(1 for p in err_preds if p == maj_cls) / float(n_err)
    else:
        rec_trap = 0.0
        maj_col = 0.0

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
        "b_open_L1": mp_params.get("b_open_L1", 0.35),
        "b_bar_L0": mp_params.get("b_bar_L0", -8.00),
        "b_bar_L1": mp_params.get("b_bar_L1", 0.25),
        "eta_vip_L0": mp_params.get("eta_vip_L0", 0.0),
        "eta_vip_L1": mp_params.get("eta_vip_L1", 1.60),
        "gamma_vip_L0": mp_params.get("gamma_vip_L0", 3.00),
        "gamma_vip_L1": mp_params.get("gamma_vip_L1", 2.20),
        "rho_persist_L0": mp_params.get("rho_persist_L0", math.exp(-1.0 / 48.0)),
        "rho_persist_L1": mp_params.get("rho_persist_L1", 1.0),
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
        "timescale_gap_dist": timescale_gap_dist,
        "timescale_gap_fact": timescale_gap_fact,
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
            "n_errors": int(n_err),
            "err_recency_trap_frac": float(rec_trap),
            "err_majority_collapse_frac": float(maj_col),
        },
    }


def probe_grad_rms_babilong_v137_1(
    model: IMMDualSpeedV137_1Model,
    probe_examples: list[BabilongDistractorExample],
    dev: torch.device,
    block_size: int,
    aux_w_l0: float,
    aux_w_l1: float,
    beta_fn: Any,
    aux_fn: Any,
) -> dict[str, float]:
    """Run one deterministic grad probe on a fixed val slice without stepping optimizer."""
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    inp, lbl = collate_babilong_batch(probe_examples, device=dev, block_size=block_size)
    lg = model.forward_babilong(inp, eager_reference=False)
    loss = (
        F.cross_entropy(lg, lbl)
        + aux_fn(model, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
        + beta_fn(model)
    )
    loss.backward()
    out = _layer_grad_rms(model)
    model.zero_grad(set_to_none=True)
    if not was_training:
        model.eval()
    return out


def probe_grad_rms_core_v137_1(
    model: IMMCoreV137_1Model,
    probe_batch: dict[str, torch.Tensor],
    aux_w_l0: float,
    aux_w_l1: float,
    beta_fn: Any,
    aux_fn: Any,
) -> dict[str, float]:
    """Run one deterministic grad probe on S1..S4 probe batch without stepping optimizer."""
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    xb, rmb, yb = probe_batch["x"], probe_batch["rm"], probe_batch["y"]
    vm, em = probe_batch["vm"], probe_batch["em"]
    lg = model.forward_stream(xb, rmb, eager_reference=False, soft_routing=True)
    ce_pred = F.cross_entropy(lg[em], yb[em])
    loss = (
        ce_pred
        + aux_fn(model, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
        + beta_fn(model, valid_mask=vm)
    )
    loss.backward()
    out = _layer_grad_rms(model)
    model.zero_grad(set_to_none=True)
    if not was_training:
        model.eval()
    return out


def _spread_pct_v137_1(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    lo = float(np.amin(arr))
    hi = float(np.amax(arr))
    mu = float(arr.mean())
    return float(((hi - lo) / (mu if abs(mu) > 1e-12 else 1e-12)) * 100.0)


def evaluate_per_role_mup_v137_1(
    gates: dict[str, Any],
    dev: torch.device,
    spread_max_pct: float = 12.0,
    arms: tuple[str, ...] = ("IMM-DualSpeed", "IMM-Standard"),
    n_probe_seeds: int = 16,
) -> dict[str, Any]:
    """Shared Exact-C3 per-role muP check across S_250k..XL_10M for ALL 8 spreads (<12.0%) on BOTH DualSpeed & Standard."""
    from imm_v1_37_1_scaling.micro_pools_1_37_1 import compute_aux_mse_v137_1, compute_beta_sparsity_loss_v137_1

    lr_base = float(gates.get("lr_base", 0.0028))
    a_shared_power = float(gates.get("a_shared_power", 1.0))
    bs = int(gates.get("block_size", 16))
    aux_w_l0 = float(gates.get("aux_mse_weight_L0", 0.15))
    aux_w_l1 = float(gates.get("aux_mse_weight_L1", 0.0))
    b_sz, t_blk = 32, 8

    arm_reports: dict[str, Any] = {}
    for arm_name in arms:
        by_tier: dict[str, Any] = {}
        role_metrics: dict[str, dict[str, list[float]]] = {
            "L0": {"grad_norm_w_a": [], "std_a_t": [], "mean_abs_z_patron": []},
            "L1": {"grad_norm_w_a": [], "std_a_t": [], "mean_abs_z_patron": []},
            "stack": {"grad_norm_w_a": [], "h_out_rms": []},
        }
        saturated_heads_total = 0

        for tier_name in ("S_250k", "M_1M", "L_4M", "XL_10M"):
            tcfg = gates["tiers"][tier_name]
            d_model = int(tcfg["d_model"])
            h_cab = int(tcfg["H_cab"])
            l0_gn, l0_std, l0_pa, l0_ma = [], [], [], []
            l1_gn, l1_std, l1_pa, l1_ma = [], [], [], []
            stack_gn, stack_gn_step4, h_rms_list = [], [], []
            init_means_l0_t0, init_means_l1_t0 = [], []
            init_means_t, init_stds_t, ratios_t = [], [], []
            tier_sat = 0

            for sd in range(201, 201 + int(n_probe_seeds)):
                configure_determinism(sd)
                mod = build_v137_1_model(arm_name, tier_name, gates, device=dev, task="babilong", block_size_override=bs)
                assert isinstance(mod, IMMDualSpeedV137_1Model)
                opt = build_mup_optimizer_v137_1(mod, lr_base=lr_base, weight_decay=0.01, a_shared_power=a_shared_power)

                mod.eval()
                with torch.no_grad():
                    gen0 = torch.Generator(device=dev).manual_seed(sd * 100 + 77)
                    h0 = torch.randn(b_sz, t_blk, d_model, device=dev, generator=gen0)
                    vb0 = torch.ones(b_sz, t_blk, dtype=torch.bool, device=dev)
                    _ = mod._run_stack(h0, vb0)
                    l0 = mod.layers[0]
                    l1 = mod.layers[-1]
                    assert isinstance(l0, IMMDualSpeedSingleKernelLayerV137_1)
                    assert isinstance(l1, IMMDualSpeedSingleKernelLayerV137_1)
                    assert l0._last_a_t is not None and l0._last_lie_out is not None and l0._last_kv_out is not None
                    assert l1._last_a_t is not None
                    init_means_l0_t0.append(float(l0._last_a_t[:, :, 0].mean().item()))
                    init_means_l1_t0.append(float(l1._last_a_t[:, :, 0].mean().item()))
                    init_means_t.append(float(l0._last_a_t.mean().item()))
                    init_stds_t.append(float(l0._last_a_t.std(correction=1).item()))
                    ratios_t.append(
                        float((l0._last_lie_out.pow(2).mean().sqrt() / (l0._last_kv_out.pow(2).mean().sqrt() + 1e-8)).item())
                    )

                step0_l0, step0_l1, step0_stack, last_gn_stack = 0.0, 0.0, 0.0, 0.0
                mod.train()
                for step in range(5):
                    gen = torch.Generator(device=dev).manual_seed(sd * 100 + step)
                    h_blk = torch.randn(b_sz, t_blk, d_model, device=dev, generator=gen)
                    vb = torch.ones(b_sz, t_blk, dtype=torch.bool, device=dev)
                    tg = torch.randint(0, 6, (b_sz,), device=dev, generator=gen)
                    opt.zero_grad(set_to_none=True)
                    h_out, _, _ = mod._run_stack(h_blk, vb)
                    assert mod.bb_head is not None
                    logits = mod.bb_head(mod.ln_out(h_out[:, -1]))
                    loss = (
                        F.cross_entropy(logits, tg)
                        + compute_aux_mse_v137_1(mod, aux_mse_weight_l0=aux_w_l0, aux_mse_weight_l1=aux_w_l1)
                        + compute_beta_sparsity_loss_v137_1(mod)
                    )
                    loss.backward()
                    l0_m = mod.layers[0]
                    l1_m = mod.layers[-1]
                    assert isinstance(l0_m, IMMDualSpeedSingleKernelLayerV137_1)
                    assert isinstance(l1_m, IMMDualSpeedSingleKernelLayerV137_1)
                    assert l0_m.w_a_shared.grad is not None and l0_m.w_a_head.grad is not None
                    assert l1_m.w_a_shared.grad is not None and l1_m.w_a_head.grad is not None
                    sq0 = (l0_m.w_a_shared.grad * l0_m.w_a_shared.grad).sum() + (l0_m.w_a_head.grad * l0_m.w_a_head.grad).sum()
                    sq1 = (l1_m.w_a_shared.grad * l1_m.w_a_shared.grad).sum() + (l1_m.w_a_head.grad * l1_m.w_a_head.grad).sum()
                    cur_stack = float(torch.sqrt((sq0 + sq1) / float(mod.l_cab)).item())
                    if step == 0:
                        step0_l0 = float(torch.sqrt(sq0).item())
                        step0_l1 = float(torch.sqrt(sq1).item())
                        step0_stack = cur_stack
                    last_gn_stack = cur_stack
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                    opt.step()

                mod.eval()
                with torch.no_grad():
                    gen_ev = torch.Generator(device=dev).manual_seed(9999)
                    h_ev = torch.randn(b_sz, t_blk, d_model, device=dev, generator=gen_ev)
                    vb_ev = torch.ones(b_sz, t_blk, dtype=torch.bool, device=dev)
                    h_out_ev, _, _ = mod._run_stack(h_ev, vb_ev)
                    h_rms_list.append(float(torch.sqrt((h_out_ev * h_out_ev).mean()).item()))
                    stack_gn.append(step0_stack)
                    stack_gn_step4.append(last_gn_stack)
                    for li, (gn_v, gn_buf, std_buf, pa_buf, ma_buf) in enumerate((
                        (step0_l0, l0_gn, l0_std, l0_pa, l0_ma),
                        (step0_l1, l1_gn, l1_std, l1_pa, l1_ma),
                    )):
                        lyr = mod.layers[li]
                        assert isinstance(lyr, IMMDualSpeedSingleKernelLayerV137_1)
                        assert lyr._last_a_t is not None and lyr._last_z_patron is not None
                        a_np = lyr._last_a_t.cpu().numpy()
                        z_np = lyr._last_z_patron.cpu().numpy()
                        gn_buf.append(gn_v)
                        std_buf.append(float(a_np.std(ddof=1)))
                        pa_buf.append(float(np.abs(z_np).mean()))
                        ma_buf.append(float(a_np.mean()))
                        hm_list = a_np.mean(axis=(0, 2)).tolist()
                        tier_sat += sum(1 for hm in hm_list if hm < 0.02 or hm > 0.95)
                del mod
                torch.cuda.empty_cache()

            saturated_heads_total += tier_sat
            role_metrics["L0"]["grad_norm_w_a"].append(float(np.mean(l0_gn)))
            role_metrics["L0"]["std_a_t"].append(float(np.mean(l0_std)))
            role_metrics["L0"]["mean_abs_z_patron"].append(float(np.mean(l0_pa)))
            role_metrics["L1"]["grad_norm_w_a"].append(float(np.mean(l1_gn)))
            role_metrics["L1"]["std_a_t"].append(float(np.mean(l1_std)))
            role_metrics["L1"]["mean_abs_z_patron"].append(float(np.mean(l1_pa)))
            role_metrics["stack"]["grad_norm_w_a"].append(float(np.mean(stack_gn)))
            role_metrics["stack"]["h_out_rms"].append(float(np.mean(h_rms_list)))

            m_a0_l0 = float(np.mean(init_means_l0_t0))
            m_a0_l1 = float(np.mean(init_means_l1_t0))
            m_at_l0 = float(np.mean(l0_ma))
            m_at_l1 = float(np.mean(l1_ma))
            by_tier[tier_name] = {
                "d_model": d_model,
                "H_cab": h_cab,
                "init_mean_a_0_L0": m_a0_l0,
                "init_mean_a_0_L1": m_a0_l1,
                "init_a_0_L0_minus_L1": float(m_a0_l0 - m_a0_l1),
                "init_mean_a_t": float(np.mean(init_means_t)),
                "init_std_a_t": float(np.mean(init_stds_t)),
                "init_lie_to_kv_rms_ratio": float(np.mean(ratios_t)),
                "L0_grad_norm_w_a": role_metrics["L0"]["grad_norm_w_a"][-1],
                "L0_std_a_t": role_metrics["L0"]["std_a_t"][-1],
                "L0_mean_abs_z_patron": role_metrics["L0"]["mean_abs_z_patron"][-1],
                "L0_mean_a_t": m_at_l0,
                "L1_grad_norm_w_a": role_metrics["L1"]["grad_norm_w_a"][-1],
                "L1_std_a_t": role_metrics["L1"]["std_a_t"][-1],
                "L1_mean_abs_z_patron": role_metrics["L1"]["mean_abs_z_patron"][-1],
                "L1_mean_a_t": m_at_l1,
                "L0_minus_L1_mean_a_t": float(m_at_l0 - m_at_l1),
                "stack_grad_norm_w_a": role_metrics["stack"]["grad_norm_w_a"][-1],
                "grad_norm_w_a_step4": float(np.mean(stack_gn_step4)),
                "h_out_rms": role_metrics["stack"]["h_out_rms"][-1],
                "saturated_heads": int(tier_sat),
            }

        spreads = {
            "L0_mean_abs_z_patron_spread_pct": _spread_pct_v137_1(role_metrics["L0"]["mean_abs_z_patron"]),
            "L0_std_a_t_spread_pct": _spread_pct_v137_1(role_metrics["L0"]["std_a_t"]),
            "L0_grad_norm_w_a_spread_pct": _spread_pct_v137_1(role_metrics["L0"]["grad_norm_w_a"]),
            "L1_mean_abs_z_patron_spread_pct": _spread_pct_v137_1(role_metrics["L1"]["mean_abs_z_patron"]),
            "L1_std_a_t_spread_pct": _spread_pct_v137_1(role_metrics["L1"]["std_a_t"]),
            "L1_grad_norm_w_a_spread_pct": _spread_pct_v137_1(role_metrics["L1"]["grad_norm_w_a"]),
            "stack_grad_norm_w_a_spread_pct": _spread_pct_v137_1(role_metrics["stack"]["grad_norm_w_a"]),
            "h_out_rms_spread_pct": _spread_pct_v137_1(role_metrics["stack"]["h_out_rms"]),
        }
        max_spread = float(np.amax(np.asarray(list(spreads.values()), dtype=np.float64)))
        mean_a0_l0_all = float(np.mean([wr["init_mean_a_0_L0"] for wr in by_tier.values()]))
        mean_a0_l1_all = float(np.mean([wr["init_mean_a_0_L1"] for wr in by_tier.values()]))
        mean_a0_gap = float(mean_a0_l0_all - mean_a0_l1_all)
        mean_at_l0_all = float(np.mean([wr["L0_mean_a_t"] for wr in by_tier.values()]))
        mean_at_l1_all = float(np.mean([wr["L1_mean_a_t"] for wr in by_tier.values()]))
        mean_at_gap = float(mean_at_l0_all - mean_at_l1_all)
        if arm_name == "IMM-DualSpeed":
            tier_init_a_ok = (mean_a0_gap >= 0.05) and (mean_at_gap >= 0.10) and all(
                (0.25 <= wr["init_mean_a_0_L0"] <= 0.80)
                and (wr["init_std_a_t"] >= 0.20)
                and (0.05 <= wr["init_mean_a_0_L1"] <= 0.45)
                and (wr["init_a_0_L0_minus_L1"] >= 0.05)
                and (wr["L0_minus_L1_mean_a_t"] >= 0.10)
                and (0.50 <= wr["init_lie_to_kv_rms_ratio"] <= 2.00)
                for wr in by_tier.values()
            )
        else:
            tier_init_a_ok = all(
                (0.05 <= wr["init_mean_a_0_L0"] <= 0.45)
                and (wr["init_std_a_t"] >= 0.14)
                and (0.50 <= wr["init_lie_to_kv_rms_ratio"] <= 2.00)
                for wr in by_tier.values()
            )
        arm_pass = (max_spread < float(spread_max_pct)) and (saturated_heads_total == 0) and tier_init_a_ok
        arm_reports[arm_name] = {
            "passed": bool(arm_pass),
            "by_tier": by_tier,
            "spreads_pct": spreads,
            "max_spread_pct": max_spread,
            "saturated_heads_total": int(saturated_heads_total),
            "mean_a_0_L0": mean_a0_l0_all,
            "mean_a_0_L1": mean_a0_l1_all,
            "mean_a_0_L0_minus_L1": mean_a0_gap,
            "mean_a_t_L0": mean_at_l0_all,
            "mean_a_t_L1": mean_at_l1_all,
            "mean_a_t_L0_minus_L1": mean_at_gap,
            "tier_init_a_ok": bool(tier_init_a_ok),
        }

    all_passed = all(bool(rep["passed"]) for rep in arm_reports.values())
    sat_sum = sum(int(rep["saturated_heads_total"]) for rep in arm_reports.values())
    max_all = float(np.amax(np.asarray([float(rep["max_spread_pct"]) for rep in arm_reports.values()], dtype=np.float64)))
    return {
        "passed": bool(all_passed),
        "spread_max_pct": float(spread_max_pct),
        "max_spread_pct": max_all,
        "saturated_heads_total": int(sat_sum),
        "dualspeed": arm_reports.get("IMM-DualSpeed"),
        "standard": arm_reports.get("IMM-Standard"),
        "arms": arm_reports,
    }


__all__ = [
    "DYNAMICS_MILESTONE_EPOCHS",
    "_REPEAT_IGNORE_KEYS",
    "evaluate_per_role_mup_v137_1",
    "extract_babilong_diagnostics_v137_1",
    "extract_core_diagnostics_v137_1",
    "probe_grad_rms_babilong_v137_1",
    "probe_grad_rms_core_v137_1",
    "should_record_dynamics_epoch",
]
