"""Stage 1.27 Forensic Diagnostics: Dynamics Curve, Slot Health, and Error Taxonomy."""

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

from imm_v1_11_1_stress.worlds_stress import TOK_OBS
from imm_v1_20_bwd.datasets_1_20 import BabilongDistractorExample, collate_babilong_diagnostic_masks
from imm_v1_27_single.baselines_1_27 import ZeroParamLastMention
from imm_v1_27_single.datasets_1_27 import collate_babilong_batch
from imm_v1_27_single.models_1_27 import (
    IMMCoreV127Model,
    IMMUnifiedSingleKernelLayerV127,
    IMMUnifiedV127Model,
    enforce_strict_fp32,
)

enforce_strict_fp32()

DYNAMICS_MILESTONE_EPOCHS: tuple[int, ...] = (0, 1, 2, 5, 10, 15)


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


def _layer_grad_rms(model: IMMCoreV127Model | IMMUnifiedV127Model) -> dict[str, float]:
    lie_grads: list[torch.Tensor] = []
    tq_grads: list[torch.Tensor] = []
    wk_grads: list[torch.Tensor] = []
    wv_grads: list[torch.Tensor] = []
    ga_grads: list[torch.Tensor] = []

    for lyr in model.layers:
        assert isinstance(lyr, IMMUnifiedSingleKernelLayerV127)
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
        if lyr.kv_wv.weight.grad is not None:
            wv_grads.append(lyr.kv_wv.weight.grad)
        for p in (lyr.w_a_shared, lyr.w_a_head, lyr.b_a_head):
            if p.grad is not None:
                ga_grads.append(p.grad)

    return {
        "grad_rms_lie_monoid": _tensor_list_rms(lie_grads),
        "grad_rms_iekf_theta_q": _tensor_list_rms(tq_grads),
        "grad_rms_kv_wk": _tensor_list_rms(wk_grads),
        "grad_rms_kv_wv": _tensor_list_rms(wv_grads),
        "grad_rms_gate_a": _tensor_list_rms(ga_grads),
    }


def _collect_slot_health_from_layers(
    r_write_list: list[torch.Tensor],
    p_read_list: list[torch.Tensor],
    k_mem_list: list[torch.Tensor],
    valid_list: list[torch.Tensor],
) -> dict[str, float]:
    """Compute slot entropy, max slot write share, dead slots frac, and off-diag key cos RMS."""
    # r_write_list[c]: [L, B, H, T, 8]
    l_cnt = int(r_write_list[0].shape[0])
    h_cnt = int(r_write_list[0].shape[2])
    k_cab = int(r_write_list[0].shape[4])

    w_sum = torch.zeros((l_cnt, h_cnt, k_cab), dtype=torch.float64)
    r_sum = torch.zeros((l_cnt, h_cnt, k_cab), dtype=torch.float64)
    tok_cnt = 0.0
    offdiag_sq_sum = 0.0
    offdiag_n = 0

    eye_k = torch.eye(k_cab, dtype=torch.float64)
    off_mask = (1.0 - eye_k) > 0.5

    for rw, pr, km, vb in zip(r_write_list, p_read_list, k_mem_list, valid_list):
        # rw: [L, B, H, T, K], vb: [B, T]
        vf = vb.to(dtype=torch.float64)[None, :, None, :, None]
        w_sum += (rw.double() * vf).sum(dim=(1, 3))
        r_sum += (pr.double() * vf).sum(dim=(1, 3))
        tok_cnt += float(vb.sum().item())

        # km: [L, B, H, K, D_KEY]
        km_u = F.normalize(km.double(), p=2, dim=-1, eps=1e-12)
        gram = torch.matmul(km_u, km_u.transpose(-1, -2))
        off = gram[..., off_mask]
        offdiag_sq_sum += float((off * off).sum().item())
        offdiag_n += int(off.numel())

    denom = tok_cnt if tok_cnt > 0.0 else 1.0
    w_share = w_sum / denom
    w_share = w_share / (w_share.sum(dim=-1, keepdim=True) + 1e-12)
    r_share = r_sum / denom
    r_share = r_share / (r_share.sum(dim=-1, keepdim=True) + 1e-12)

    log_k = math.log(float(k_cab))
    w_ent = float((-(w_share * torch.log(w_share + 1e-12)).sum(dim=-1) / log_k).mean().item())
    r_ent = float((-(r_share * torch.log(r_share + 1e-12)).sum(dim=-1) / log_k).mean().item())
    max_share = float(w_share.amax(dim=-1).mean().item())
    dead_frac = float((w_share < 0.01).float().mean().item())
    off_rms = math.sqrt(offdiag_sq_sum / float(offdiag_n)) if offdiag_n > 0 else 0.0

    return {
        "write_slot_entropy_norm": w_ent,
        "read_slot_entropy_norm": r_ent,
        "max_slot_write_share": max_share,
        "dead_slots_frac": dead_frac,
        "key_offdiag_cos_rms": off_rms,
    }


@torch.no_grad()
def extract_babilong_diagnostics_v127(
    model: IMMUnifiedV127Model,
    examples: list[BabilongDistractorExample],
    room_token_patterns: dict[int, list[list[int]]],
    majority_class: int,
    dev: torch.device,
    block_size: int,
    batch_size: int = 64,
    eager_reference: bool = False,
) -> dict[str, Any]:
    """Compute gate stats, slot_health, and BABILong error_taxonomy (incl. write vs read miss)."""
    assert not eager_reference, "Diagnostics must run on CUDA kernel, never eager_reference"
    was_training = model.training
    model.eval()
    ratio = int(block_size) // 8
    assert int(block_size) % 8 == 0 and ratio >= 1

    last_mention = ZeroParamLastMention(room_token_patterns)
    fact_a_vals: list[torch.Tensor] = []
    dist_a_vals: list[torch.Tensor] = []
    w_kv_vals: list[torch.Tensor] = []
    gamma_vals: list[torch.Tensor] = []
    lie_rms_list: list[float] = []
    kv_rms_list: list[float] = []
    min_eig_lam = float("inf")

    r_write_chunks: list[torch.Tensor] = []
    p_read_chunks: list[torch.Tensor] = []
    k_mem_chunks: list[torch.Tensor] = []
    valid_chunks: list[torch.Tensor] = []

    all_preds: list[int] = []
    all_labels: list[int] = []
    all_recency_preds: list[int] = []
    all_retained_flags: list[bool] = []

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

        # Collect layer telemetry populated during forward_babilong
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

        a_ls, w_ls, g_ls, k_ls, rw_ls, pr_ls, km_ls = [], [], [], [], [], [], []
        for lyr in model.layers:
            assert isinstance(lyr, IMMUnifiedSingleKernelLayerV127)
            assert lyr._last_a_t is not None and lyr._last_w_kv is not None and lyr._last_gamma_t is not None
            assert lyr._last_k_t is not None and lyr._last_r_write is not None and lyr._last_p_read is not None
            assert lyr._last_K_mem_T is not None and lyr._last_lam_T is not None
            assert lyr._last_lie_out is not None and lyr._last_kv_out is not None

            a_ls.append(lyr._last_a_t)
            w_ls.append(lyr._last_w_kv)
            g_ls.append(lyr._last_gamma_t)
            k_ls.append(lyr._last_k_t)
            rw_ls.append(lyr._last_r_write)
            pr_ls.append(lyr._last_p_read)
            km_ls.append(lyr._last_K_mem_T)

            vf3 = valid_blk.unsqueeze(-1).double()
            denom_v = float(valid_blk.sum().item()) * float(model.d_model)
            if denom_v > 0.0:
                lo_d = lyr._last_lie_out.double() * vf3
                ko_d = lyr._last_kv_out.double() * vf3
                lie_rms_list.append(math.sqrt(float((lo_d * lo_d).sum().item()) / denom_v))
                kv_rms_list.append(math.sqrt(float((ko_d * ko_d).sum().item()) / denom_v))

            lam_sym = 0.5 * (lyr._last_lam_T + lyr._last_lam_T.transpose(-1, -2))
            e_min = float(torch.linalg.eigvalsh(lam_sym).amin().item())
            if e_min < min_eig_lam:
                min_eig_lam = e_min

        a_heads = torch.stack(a_ls, dim=0).mean(dim=0).transpose(1, 2)  # [B, T, H]
        w_heads = torch.stack(w_ls, dim=0).mean(dim=0).transpose(1, 2)
        g_heads = torch.stack(g_ls, dim=0).mean(dim=0).transpose(1, 2)
        if bool(fact_blk.any()):
            fact_a_vals.append(a_heads[fact_blk].cpu())
        if bool(dist_blk.any()):
            dist_a_vals.append(a_heads[dist_blk].cpu())
        if bool(valid_blk.any()):
            w_kv_vals.append(w_heads[valid_blk].cpu())
            gamma_vals.append(g_heads[valid_blk].cpu())

        k_all = torch.stack(k_ls, dim=0)     # [L, B, H, T, D_KEY]
        km_all = torch.stack(km_ls, dim=0)   # [L, B, H, 8, D_KEY]
        r_write_chunks.append(torch.stack(rw_ls, dim=0).cpu())
        p_read_chunks.append(torch.stack(pr_ls, dim=0).cpu())
        k_mem_chunks.append(km_all.cpu())
        valid_chunks.append(valid_blk.cpu())

        # Fact key retention check: max_s cos(k_fact_unit, K_mem_T[s]) >= 0.50 across all (L, H)
        k_u = F.normalize(k_all, p=2, dim=-1, eps=1e-12)
        km_u = F.normalize(km_all, p=2, dim=-1, eps=1e-12)
        # cos_mat: [L, B, H, T, 8] -> max over s, L, H -> [B, T]
        cos_max_per_t = torch.einsum("lbhtd,lbhsd->lbhts", k_u, km_u).amax(dim=(0, 2, 4))
        for bi in range(b_sz):
            fb_i = fact_blk[bi]
            if bool(fb_i.any()):
                min_fact_cos = float(cos_max_per_t[bi][fb_i].amin().item())
                all_retained_flags.append(min_fact_cos >= 0.50)
            else:
                all_retained_flags.append(True)

    if was_training:
        model.train()

    a_fact_mean = float(torch.cat(fact_a_vals, dim=0).double().mean().item()) if fact_a_vals else 0.0
    a_dist_mean = float(torch.cat(dist_a_vals, dim=0).double().mean().item()) if dist_a_vals else 0.0
    w_kv_mean = float(torch.cat(w_kv_vals, dim=0).double().mean().item()) if w_kv_vals else 0.0
    gamma_rot_mean = float(torch.cat(gamma_vals, dim=0).double().mean().item()) if gamma_vals else 0.0
    rms_lie = float(np.mean(lie_rms_list)) if lie_rms_list else 0.0
    rms_kv = float(np.mean(kv_rms_list)) if kv_rms_list else 0.0
    alpha_kv_mean = float(
        np.mean([float(F.softplus(lyr.alpha_kv_raw).mean().item()) for lyr in model.layers])
    )

    slot_health = _collect_slot_health_from_layers(r_write_chunks, p_read_chunks, k_mem_chunks, valid_chunks)

    err_indices = [i for i, (p, y) in enumerate(zip(all_preds, all_labels)) if p != y]
    n_err = len(err_indices)
    if n_err > 0:
        rec_trap = sum(1 for i in err_indices if all_preds[i] == all_recency_preds[i]) / float(n_err)
        maj_col = sum(1 for i in err_indices if all_preds[i] == int(majority_class)) / float(n_err)
        read_miss = sum(1 for i in err_indices if all_retained_flags[i]) / float(n_err)
        write_miss = 1.0 - read_miss
    else:
        rec_trap = 0.0
        maj_col = 0.0
        read_miss = 0.0
        write_miss = 0.0

    return {
        "gate_stats": {
            "a_fact_mean": a_fact_mean,
            "a_distractor_mean": a_dist_mean,
            "a_diff": float(a_fact_mean - a_dist_mean),
            "w_kv_mean": w_kv_mean,
            "gamma_rot_mean": gamma_rot_mean,
            "rms_lie_out": rms_lie,
            "rms_kv_out": rms_kv,
            "lie_to_kv_rms_ratio": float(rms_lie / (rms_kv + 1e-8)),
            "alpha_kv_mean": alpha_kv_mean,
            "min_eig_lambda": float(min_eig_lam if math.isfinite(min_eig_lam) else 0.3),
        },
        "slot_health": slot_health,
        "error_taxonomy": {
            "n_total": len(all_labels),
            "n_errors": int(n_err),
            "err_recency_trap_frac": float(rec_trap),
            "err_majority_collapse_frac": float(maj_col),
            "err_write_retention_miss_frac": float(write_miss),
            "err_read_composition_miss_frac": float(read_miss),
        },
    }


@torch.no_grad()
def extract_core_diagnostics_v127(
    model: IMMCoreV127Model,
    suite: dict[str, dict[str, Any]],
    val_in: dict[str, dict[str, torch.Tensor]],
    val_logits: dict[str, np.ndarray],
    dev: torch.device,
    eager_reference: bool = False,
) -> dict[str, Any]:
    """Compute gate stats, slot_health, and Core_88k error_taxonomy on S1..S4 val split."""
    assert not eager_reference, "Diagnostics must run on CUDA kernel, never eager_reference"
    was_training = model.training
    model.eval()

    obs_a_vals: list[torch.Tensor] = []
    sil_a_vals: list[torch.Tensor] = []
    w_kv_vals: list[torch.Tensor] = []
    gamma_vals: list[torch.Tensor] = []
    lie_rms_list: list[float] = []
    kv_rms_list: list[float] = []
    min_eig_lam = float("inf")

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

        a_ls, w_ls, g_ls, rw_ls, pr_ls, km_ls = [], [], [], [], [], []
        for lyr in model.layers:
            assert isinstance(lyr, IMMUnifiedSingleKernelLayerV127)
            assert lyr._last_a_t is not None and lyr._last_w_kv is not None and lyr._last_gamma_t is not None
            assert lyr._last_r_write is not None and lyr._last_p_read is not None
            assert lyr._last_K_mem_T is not None and lyr._last_lam_T is not None
            assert lyr._last_lie_out is not None and lyr._last_kv_out is not None

            a_ls.append(lyr._last_a_t)
            w_ls.append(lyr._last_w_kv)
            g_ls.append(lyr._last_gamma_t)
            rw_ls.append(lyr._last_r_write)
            pr_ls.append(lyr._last_p_read)
            km_ls.append(lyr._last_K_mem_T)

            vf3 = valid_blk.unsqueeze(-1).double()
            denom_v = float(valid_blk.sum().item()) * float(model.d_model)
            if denom_v > 0.0:
                lo_d = lyr._last_lie_out.double() * vf3
                ko_d = lyr._last_kv_out.double() * vf3
                lie_rms_list.append(math.sqrt(float((lo_d * lo_d).sum().item()) / denom_v))
                kv_rms_list.append(math.sqrt(float((ko_d * ko_d).sum().item()) / denom_v))

            lam_sym = 0.5 * (lyr._last_lam_T + lyr._last_lam_T.transpose(-1, -2))
            e_min = float(torch.linalg.eigvalsh(lam_sym).amin().item())
            if e_min < min_eig_lam:
                min_eig_lam = e_min

        a_heads = torch.stack(a_ls, dim=0).mean(dim=0).transpose(1, 2)
        w_heads = torch.stack(w_ls, dim=0).mean(dim=0).transpose(1, 2)
        g_heads = torch.stack(g_ls, dim=0).mean(dim=0).transpose(1, 2)
        if bool(obs_m.any()):
            obs_a_vals.append(a_heads[obs_m].cpu())
        if bool(sil_m.any()):
            sil_a_vals.append(a_heads[sil_m].cpu())
        if bool(valid_blk.any()):
            w_kv_vals.append(w_heads[valid_blk].cpu())
            gamma_vals.append(g_heads[valid_blk].cpu())

        r_write_chunks.append(torch.stack(rw_ls, dim=0).cpu())
        p_read_chunks.append(torch.stack(pr_ls, dim=0).cpu())
        k_mem_chunks.append(torch.stack(km_ls, dim=0).cpu())
        valid_chunks.append(valid_blk.cpu())

        # Recency proxy on Core: most recent observed ground-truth state prior to t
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

    a_fact_mean = float(torch.cat(obs_a_vals, dim=0).double().mean().item()) if obs_a_vals else 0.0
    a_dist_mean = float(torch.cat(sil_a_vals, dim=0).double().mean().item()) if sil_a_vals else 0.0
    w_kv_mean = float(torch.cat(w_kv_vals, dim=0).double().mean().item()) if w_kv_vals else 0.0
    gamma_rot_mean = float(torch.cat(gamma_vals, dim=0).double().mean().item()) if gamma_vals else 0.0
    rms_lie = float(np.mean(lie_rms_list)) if lie_rms_list else 0.0
    rms_kv = float(np.mean(kv_rms_list)) if kv_rms_list else 0.0
    alpha_kv_mean = float(
        np.mean([float(F.softplus(lyr.alpha_kv_raw).mean().item()) for lyr in model.layers])
    )
    slot_health = _collect_slot_health_from_layers(r_write_chunks, p_read_chunks, k_mem_chunks, valid_chunks)

    n_err = len(err_preds)
    if n_err > 0:
        rec_trap = sum(1 for p, r in zip(err_preds, err_recency) if p == r) / float(n_err)
        maj_col = sum(1 for p in err_preds if p == maj_cls) / float(n_err)
    else:
        rec_trap = 0.0
        maj_col = 0.0

    return {
        "gate_stats": {
            "a_fact_mean": a_fact_mean,
            "a_distractor_mean": a_dist_mean,
            "a_diff": float(a_fact_mean - a_dist_mean),
            "w_kv_mean": w_kv_mean,
            "gamma_rot_mean": gamma_rot_mean,
            "rms_lie_out": rms_lie,
            "rms_kv_out": rms_kv,
            "lie_to_kv_rms_ratio": float(rms_lie / (rms_kv + 1e-8)),
            "alpha_kv_mean": alpha_kv_mean,
            "min_eig_lambda": float(min_eig_lam if math.isfinite(min_eig_lam) else 0.3),
        },
        "slot_health": slot_health,
        "error_taxonomy": {
            "n_errors": int(n_err),
            "err_recency_trap_frac": float(rec_trap),
            "err_majority_collapse_frac": float(maj_col),
        },
    }


def probe_grad_rms_babilong_v127(
    model: IMMUnifiedV127Model,
    probe_examples: list[BabilongDistractorExample],
    dev: torch.device,
    block_size: int,
    aux_w: float,
    beta_w: float,
    aux_fn: Any,
) -> dict[str, float]:
    """Run one deterministic grad probe on a fixed val/train slice without stepping optimizer."""
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    inp, lbl = collate_babilong_batch(probe_examples, device=dev, block_size=block_size)
    lg = model.forward_babilong(inp, eager_reference=False)
    loss = F.cross_entropy(lg, lbl) + float(aux_w) * aux_fn(model) + float(beta_w) * model._last_a_mean
    loss.backward()
    out = _layer_grad_rms(model)
    model.zero_grad(set_to_none=True)
    if not was_training:
        model.eval()
    return out


def probe_grad_rms_core_v127(
    model: IMMCoreV127Model,
    probe_batch: dict[str, torch.Tensor],
    aux_w: float,
    beta_w: float,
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
    a_reg = float(beta_w) * model._last_a_t.squeeze(-1)[vm].mean() if (model._last_a_t is not None and vm.any()) else xb.new_zeros(())
    loss = ce_pred + float(aux_w) * aux_fn(model) + a_reg
    loss.backward()
    out = _layer_grad_rms(model)
    model.zero_grad(set_to_none=True)
    if not was_training:
        model.eval()
    return out


__all__ = [
    "DYNAMICS_MILESTONE_EPOCHS",
    "extract_babilong_diagnostics_v127",
    "extract_core_diagnostics_v127",
    "probe_grad_rms_babilong_v127",
    "probe_grad_rms_core_v127",
    "should_record_dynamics_epoch",
]
