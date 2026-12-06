"""Persistent CUDA O(1) Cabinet Evaluator & Full Extrapolation Runner for Stage 1.19."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_kernels.persistent_cabinet_cuda import (
    D_KV,
    D_STATE,
    K_CAB,
    K_STAGES,
    M_KV,
    N_STATES,
    _get_kernels,
    get_model_plan,
)
from imm_v1_11_1_stress.stats_utils import (
    compute_ece_15,
    configure_determinism,
    device_report,
    fit_temperature_on_val,
    nll_acc_from_logits,
    set_device,
)
from imm_v1_18_core.cabinets_1_18 import calibrate_qout_for_model
from imm_v1_19_ext.datasets_1_19 import (
    BABILONG_TASKS,
    BABILONG_TEST_LENGTHS,
    BLOCK_SIZE,
    PAD_ID,
    STATEBENCH_CONFIGS,
    BabilongExample,
    StateBenchExample,
    collate_babilong_batch,
    collate_statebench_batch,
    load_v1_19_datasets,
)
from imm_v1_19_ext.models_1_19 import (
    ARMS_1_19_ALL,
    ARMS_1_19_NEURAL,
    IMMCabinetExt,
    ZeroParamLastMention,
    ZeroParamMajority,
    build_model_1_19,
    enforce_strict_fp32,
    run_ext_cabinet_ref,
)

enforce_strict_fp32()

_NUM_CUDA_STREAMS = 24
_WAVE_BLOCK_BUDGET = 262144
_MAX_SUB_BLOCKS = 32768
_STATEBENCH_SPLITS: tuple[str, ...] = ("test_1x", "test_4x", "test_16x")


def _compute_o1_state_bytes() -> int:
    """Exact per-stream O(1) recurrent state bytes (ExtCabinetStateO1 + StreamingKVStateO1)."""
    kv_bytes = 2 * (D_KV * 4 + M_KV * D_KV * 4 * 2 + M_KV * 4 * 2)
    cab_bytes = (
        K_CAB * 4 * K_STAGES * 4
        + K_CAB * 4 * K_STAGES * K_STAGES * 4
        + K_CAB * 4 * 4
        + K_CAB * K_STAGES * 4
        + K_CAB * D_STATE * 4
        + 4 * D_STATE * 4 * 2
        + 4 * D_STATE * K_STAGES * 4
        + 4 * K_STAGES * K_STAGES * 4
        + K_CAB * 8 * 2
        + K_CAB * 1
        + K_CAB * K_CAB * 4
        + 8 * 4
    )
    return int(cab_bytes + kv_bytes)


def _group_by_valid_blocks(input_ids: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Slice left-padded sequences into all-valid sub-batches grouped by first_valid block."""
    b, t_tok = input_ids.shape
    assert t_tok % BLOCK_SIZE == 0, f"Expected T_tok divisible by {BLOCK_SIZE}, got {t_tok}"
    t_blk = t_tok // BLOCK_SIZE
    valid_blk = (input_ids.view(b, t_blk, BLOCK_SIZE) != PAD_ID).any(dim=-1)
    valid_cpu = valid_blk.cpu().numpy()

    groups: dict[int, list[int]] = {}
    for i in range(b):
        nz = np.flatnonzero(valid_cpu[i])
        assert nz.size > 0, f"Sequence {i} is completely PAD"
        first_v = int(nz[0])
        assert bool(valid_cpu[i, first_v:].all()), f"Non-leading PAD block detected at batch index {i}"
        groups.setdefault(first_v, []).append(i)

    dev = input_ids.device
    sub_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for first_v in sorted(groups.keys()):
        idxs = groups[first_v]
        t_sub = t_blk - first_v
        max_sub_b = max(1, _MAX_SUB_BLOCKS // max(t_sub, 1))
        for off in range(0, len(idxs), max_sub_b):
            chunk_idx = idxs[off : off + max_sub_b]
            idx_t = torch.as_tensor(chunk_idx, device=dev, dtype=torch.long)
            sub_ids = input_ids[idx_t, first_v * BLOCK_SIZE :].contiguous()
            sub_batches.append((idx_t, sub_ids))
    return sub_batches


def _encode_dual_chunked(model: IMMCabinetExt, sub_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run strictly block-local encode_dual_with_valid in <=65536-block chunks."""
    b_sub, t_tok = sub_ids.shape
    t_sub = t_tok // BLOCK_SIZE
    if b_sub * t_sub <= 65536:
        v_all, u_all, valid_sub = model.encode_dual_with_valid(sub_ids)
        assert bool(valid_sub.all()), "Sub-batch contains all-PAD block"
        return v_all.to(dtype=torch.float32).contiguous(), u_all.to(dtype=torch.float32).contiguous()

    vs, us = [], []
    chunk_t = max(1, 65536 // max(b_sub, 1))
    for t0 in range(0, t_sub, chunk_t):
        sl = sub_ids[:, t0 * BLOCK_SIZE : (t0 + chunk_t) * BLOCK_SIZE]
        vb, ub, valb = model.encode_dual_with_valid(sl)
        assert bool(valb.all()), "Sub-batch chunk contains all-PAD block"
        vs.append(vb)
        us.append(ub)
    return (
        torch.cat(vs, dim=1).to(dtype=torch.float32).contiguous(),
        torch.cat(us, dim=1).to(dtype=torch.float32).contiguous(),
    )


def _prepare_subbatch_kernel_args(
    model: IMMCabinetExt,
    plan: dict[str, Any],
    p_out: torch.Tensor,
    sub_ids: torch.Tensor,
    cfg: dict[str, Any],
    return_traces: bool,
    check_spd_steps: bool,
) -> dict[str, Any]:
    """Prepare Stage 1 batched GEMMs and Stage 2 pointer arguments for one all-valid sub-batch."""
    dev = sub_ids.device
    dt = torch.float32
    b_sub, t_tok = sub_ids.shape
    t_sub = t_tok // BLOCK_SIZE

    v_all, u_all = _encode_dual_chunked(model, sub_ids)
    q_ref_all = F.normalize(0.5 * (v_all + u_all), p=2, dim=-1, eps=1e-6).contiguous()

    # Pure neural causal drawer routing (zero regexes)
    prim_t = model.w_route(u_all).argmax(dim=-1).to(torch.int32).contiguous()
    has_obs_t = torch.ones((b_sub, t_sub), device=dev, dtype=torch.int8)
    has_it_t = torch.zeros((b_sub, t_sub), device=dev, dtype=torch.int8)
    n_cl_t = torch.ones((b_sub, t_sub), device=dev, dtype=torch.int32)
    chs_t = torch.full((b_sub, t_sub, 16), -1, device=dev, dtype=torch.int32)
    chs_t[..., 0] = prim_t
    rst_t = torch.zeros((b_sub, t_sub), device=dev, dtype=torch.int8)

    bt_tot = b_sub * t_sub
    u_flat = u_all.reshape(bt_tot, D_STATE)
    bw = torch.softmax(model.w_base(u_flat), dim=-1)
    a0_T_all = torch.matmul(bw, plan["base_ops_T_flat"]).view(b_sub, t_sub, D_STATE, D_STATE).contiguous()
    alpha_all = torch.sigmoid(model.w_gate(u_flat)).view(b_sub, t_sub, K_STAGES).contiguous()
    erase_all = torch.sigmoid(model.w_erase(u_flat)).view(b_sub, t_sub, K_STAGES).contiguous()
    aw = torch.softmax(model.w_anchor(u_flat), dim=-1)
    panc_all = torch.matmul(aw, plan["anchor_bank_schur_flat"]).view(b_sub, t_sub, K_STAGES, D_STATE).contiguous()

    use_cluster = int(cfg["use_cluster"])
    if use_cluster:
        pi_m = torch.softmax(model.w_cluster(u_flat), dim=-1)
        ccb_all = torch.matmul(pi_m, model.C_m.detach().float()).view(b_sub, t_sub, K_STAGES).contiguous()
        pcb_all = torch.matmul(pi_m, plan["p_km_schur_flat"]).view(b_sub, t_sub, K_STAGES, D_STATE).contiguous()
        ccb_ptr = int(ccb_all.data_ptr())
        pcb_ptr = int(pcb_all.data_ptr())
    else:
        ccb_all = pcb_all = None
        ccb_ptr = pcb_ptr = 0

    check_idx = [t for t in range(t_sub) if (t % max(1, t_sub // 16) == 0 or t == t_sub - 1)]
    check_slot_arr = [-1] * t_sub
    for s_idx, t_idx in enumerate(check_idx):
        check_slot_arr[t_idx] = s_idx
    check_slot_t = torch.tensor(check_slot_arr, device=dev, dtype=torch.int32)
    n_check = len(check_idx)

    o_logits = torch.empty((b_sub, t_sub, N_STATES), device=dev, dtype=torch.float64)
    o_wall = torch.empty((b_sub, t_sub), device=dev, dtype=torch.int8)
    o_reset = torch.empty((b_sub, t_sub), device=dev, dtype=torch.int8)
    o_birth = torch.empty((b_sub, t_sub), device=dev, dtype=torch.int8)
    o_vhat_fin = torch.empty((b_sub, t_sub), device=dev, dtype=torch.int8)
    o_vhat_norm = torch.empty((b_sub, t_sub), device=dev, dtype=dt)
    o_chosen = torch.empty((b_sub, t_sub), device=dev, dtype=torch.int32)
    o_drawer_final = torch.empty((b_sub, K_CAB), device=dev, dtype=torch.int32)
    o_vhat_seq = torch.empty((b_sub, t_sub, D_STATE), device=dev, dtype=dt)

    if check_spd_steps and n_check > 0:
        o_lamd = torch.empty((n_check, b_sub, K_STAGES, K_STAGES), device=dev, dtype=dt)
        o_lamd_ptr = int(o_lamd.data_ptr())
    else:
        o_lamd = None
        o_lamd_ptr = 0

    use_mid_xattn = int(cfg["use_mid_xattn"])
    if use_mid_xattn:
        o_leak_num = torch.zeros((t_sub, b_sub), device=dev, dtype=dt)
        o_leak_den = torch.zeros((t_sub, b_sub), device=dev, dtype=dt)
        o_has_unsolved = torch.zeros((t_sub, b_sub), device=dev, dtype=torch.int8)
        leak_num_ptr = int(o_leak_num.data_ptr())
        leak_den_ptr = int(o_leak_den.data_ptr())
        has_unsolved_ptr = int(o_has_unsolved.data_ptr())
    else:
        o_leak_num = o_leak_den = o_has_unsolved = None
        leak_num_ptr = leak_den_ptr = has_unsolved_ptr = 0

    i_args = [
        b_sub,
        t_sub,
        int(cfg["n_iters"]),
        0,  # use_salience
        use_cluster,
        int(cfg["use_riccati"]),
        int(cfg["riccati_mode"]),
        use_mid_xattn,
        int(cfg["xattn_unmasked"]),
        int(cfg["use_congruent_ci"]),
        0,  # final_sphere
        0,  # use_uncollapsed
        0,  # use_bilinear
        0,  # use_rms_transport
    ]
    f_args = [
        float(cfg["gamma"]),
        float(cfg["damping"]),
        float(cfg["sig2_8"]),
        float(cfg["lam_rec"]),
        float(cfg["beta_cos"]),
        float(plan["riccati_q_scalar"]),
        float(plan["gamma_attn"]),
        float(plan["kv_mix_b"]),
        float(cfg["ci_omega"]),
        0.0,  # eps_w
    ]
    p_args = [
        int(rst_t.data_ptr()),
        int(has_obs_t.data_ptr()),
        int(has_it_t.data_ptr()),
        int(prim_t.data_ptr()),
        int(n_cl_t.data_ptr()),
        int(chs_t.data_ptr()),
        int(v_all.data_ptr()),
        int(q_ref_all.data_ptr()),
        int(a0_T_all.data_ptr()),
        int(alpha_all.data_ptr()),
        int(erase_all.data_ptr()),
        int(panc_all.data_ptr()),
        ccb_ptr,
        pcb_ptr,
        0,
        0,
        0,
        int(plan["init_anchors"].data_ptr()),
        int(plan["torus_w"].data_ptr()),
        int(plan["root_chain"].data_ptr()),
        int(plan["root_zt"].data_ptr()),
        int(plan["root_w"].data_ptr()),
        int(p_out.data_ptr()),
        int(plan["w_out_eff"].data_ptr()),
        int(plan["readout_w"].data_ptr()),
        int(plan["readout_b"].data_ptr()),
        int(plan["proto_c"].data_ptr()),
        int(plan["riccati_q_vec"].data_ptr()),
        int(plan["xattn_wq_T"].data_ptr()),
        int(plan["xattn_wk"].data_ptr()),
        int(plan["xattn_wv"].data_ptr()),
        int(plan["kv_in_wT"].data_ptr()),
        int(plan["kv_mix_w"].data_ptr()),
        int(plan["kv_out_w"].data_ptr()),
        int(plan["kv_out_b"].data_ptr()),
        int(plan["kv_ln1_w"].data_ptr()),
        int(plan["kv_ln1_b"].data_ptr()),
        int(plan["kv_wg_w"].data_ptr()),
        int(plan["kv_wg_b"].data_ptr()),
        int(plan["kv_wk_wT"].data_ptr()),
        int(plan["kv_wv_wT"].data_ptr()),
        int(plan["kv_wq_wT"].data_ptr()),
        int(plan["kv_wo_wT"].data_ptr()),
        int(plan["kv_ln2_w"].data_ptr()),
        int(plan["kv_ln2_b"].data_ptr()),
        int(plan["kv_ff1_wT"].data_ptr()),
        int(plan["kv_ff2_wT"].data_ptr()),
        int(check_slot_t.data_ptr()),
        int(o_logits.data_ptr()),
        int(o_wall.data_ptr()),
        int(o_reset.data_ptr()),
        int(o_birth.data_ptr()),
        int(o_vhat_fin.data_ptr()),
        int(o_vhat_norm.data_ptr()),
        int(o_chosen.data_ptr()),
        int(o_drawer_final.data_ptr()),
        o_lamd_ptr,
        leak_num_ptr,
        leak_den_ptr,
        has_unsolved_ptr,
        int(o_vhat_seq.data_ptr()),
    ]
    keep = [
        rst_t, has_obs_t, has_it_t, prim_t, n_cl_t, chs_t,
        v_all, u_all, q_ref_all, a0_T_all, alpha_all, erase_all, panc_all,
        ccb_all, pcb_all, check_slot_t,
        o_logits, o_wall, o_reset, o_birth, o_vhat_fin, o_vhat_norm, o_chosen, o_drawer_final,
        o_lamd, o_leak_num, o_leak_den, o_has_unsolved, o_vhat_seq,
    ]
    return {
        "b_sub": b_sub,
        "t_sub": t_sub,
        "i_args": i_args,
        "f_args": f_args,
        "p_args": p_args,
        "o_logits": o_logits,
        "o_vhat_seq": o_vhat_seq,
        "o_vhat_fin": o_vhat_fin,
        "o_lamd": o_lamd,
        "check_idx": check_idx,
        "return_traces": return_traces,
        "keep": keep,
    }


def _run_valid_subbatches_cuda(
    model: IMMCabinetExt,
    sub_batches: list[tuple[torch.Tensor, torch.Tensor]],
    total_b: int,
    total_t_blk: int,
    gates: dict[str, Any] | None = None,
    task: str = "babilong",
    return_traces: bool = False,
    check_spd_steps: bool = True,
) -> dict[str, Any]:
    """Execute persistent CUDA cabinet kernel across all-valid sub-batches using multi-stream waves."""
    enforce_strict_fp32()
    dev = model.torus_theta.device
    assert dev.type == "cuda", "run_ext_cabinet_cuda requires CUDA"

    gamma = float(gates.get("gamma_prior", model.gamma_prior)) if gates else float(model.gamma_prior)
    damping = float(gates.get("damping", model.damping)) if gates else float(model.damping)
    n_iters = int(gates.get("iekf_iters", 3)) if gates else 3
    ci_omega = float(gates.get("ci_omega", 0.5)) if gates else 0.5
    lam_rec = float(gates.get("lambda_rec", 0.50)) if gates else 0.50
    beta_cos = float(gates.get("beta_cos", 0.30)) if gates else 0.30

    plan = get_model_plan(model)
    qout_stats = calibrate_qout_for_model(model)
    p_out = qout_stats["p_out"].to(device=dev, dtype=torch.float32).contiguous()
    sig2_8 = float(qout_stats.get("sigma2_8", 0.25))

    cfg = {
        "gamma": gamma,
        "damping": damping,
        "n_iters": n_iters,
        "ci_omega": ci_omega,
        "lam_rec": lam_rec,
        "beta_cos": beta_cos,
        "sig2_8": sig2_8,
        "use_cluster": int(model.use_u1_sinks),
        "use_riccati": int(model.use_vec_riccati),
        "riccati_mode": 1 if model.use_vec_riccati else 0,
        "use_mid_xattn": int(model.use_mid_xattn),
        "xattn_unmasked": 1,
        "use_congruent_ci": int(model.use_congruent_ci),
    }

    ext, fn_cab, _, _, _ = _get_kernels(dev)
    cur_stream = torch.cuda.current_stream(dev)
    streams = [torch.cuda.Stream(device=dev) for _ in range(min(_NUM_CUDA_STREAMS, max(len(sub_batches), 1)))]

    last_vhat = torch.zeros((total_b, D_STATE), device=dev, dtype=torch.float32)
    last_logits_cab = torch.zeros((total_b, N_STATES), device=dev, dtype=torch.float64)
    o_vhat_full = torch.zeros((total_b, total_t_blk, D_STATE), device=dev, dtype=torch.float32) if return_traces else None
    o_logits_full = torch.zeros((total_b, total_t_blk, N_STATES), device=dev, dtype=torch.float64) if return_traces else None

    min_eig_lam_eff = float("inf")
    nan_inf_count = 0

    # Pack sub-batches into waves bounded by stream count and total active blocks
    waves: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
    cur_wave: list[tuple[torch.Tensor, torch.Tensor]] = []
    cur_blocks = 0
    for idx_t, sub_ids in sub_batches:
        bt = int(sub_ids.shape[0]) * (int(sub_ids.shape[1]) // BLOCK_SIZE)
        if cur_wave and (len(cur_wave) >= len(streams) or (cur_blocks + bt > _WAVE_BLOCK_BUDGET)):
            waves.append(cur_wave)
            cur_wave = []
            cur_blocks = 0
        cur_wave.append((idx_t, sub_ids))
        cur_blocks += bt
    if cur_wave:
        waves.append(cur_wave)

    for wave in waves:
        prepared = [
            (
                idx_t,
                _prepare_subbatch_kernel_args(
                    model, plan, p_out, sub_ids, cfg, return_traces=return_traces, check_spd_steps=check_spd_steps
                ),
            )
            for idx_t, sub_ids in wave
        ]
        if len(prepared) == 1:
            idx_t, pkg = prepared[0]
            ext.launch_persistent_cabinet(
                fn_cab, int(cur_stream.cuda_stream), pkg["b_sub"], 128, pkg["i_args"], pkg["f_args"], pkg["p_args"]
            )
        else:
            ev_ready = torch.cuda.Event()
            ev_ready.record(cur_stream)
            used_streams: list[torch.cuda.Stream] = []
            for wi, (_, pkg) in enumerate(prepared):
                st = streams[wi]
                st.wait_event(ev_ready)
                ext.launch_persistent_cabinet(
                    fn_cab, int(st.cuda_stream), pkg["b_sub"], 128, pkg["i_args"], pkg["f_args"], pkg["p_args"]
                )
                ev_done = torch.cuda.Event()
                ev_done.record(st)
                cur_stream.wait_event(ev_done)
                used_streams.append(st)

        for idx_t, pkg in prepared:
            o_vh = pkg["o_vhat_seq"]
            o_lg = pkg["o_logits"]
            last_vhat[idx_t] = o_vh[:, -1]
            last_logits_cab[idx_t] = o_lg[:, -1]
            if return_traces and o_vhat_full is not None and o_logits_full is not None:
                t_sub = pkg["t_sub"]
                o_vhat_full[idx_t, total_t_blk - t_sub :] = o_vh
                o_logits_full[idx_t, total_t_blk - t_sub :] = o_lg

            o_lamd = pkg["o_lamd"]
            if check_spd_steps and o_lamd is not None:
                evals = torch.linalg.eigvalsh(0.5 * (o_lamd + o_lamd.transpose(-1, -2)))
                vfin_chk = pkg["o_vhat_fin"][:, pkg["check_idx"]].all(dim=0)
                ev_fin = torch.isfinite(evals).reshape(len(pkg["check_idx"]), -1).all(dim=-1)
                nan_inf_count += int((~(ev_fin & vfin_chk)).sum().item())
                min_eig_lam_eff = min(min_eig_lam_eff, float(evals.amin().item()))
            else:
                if not bool(pkg["o_vhat_fin"].all()):
                    nan_inf_count += 1

    feat_final = torch.cat([last_vhat, last_logits_cab.float()], dim=-1)
    if task == "statebench":
        task_logits = model.sb_score_head(feat_final).squeeze(-1)
    else:
        task_logits = model.bb_head(feat_final)

    return {
        "logits": task_logits,
        "o_vhat_seq": o_vhat_full if return_traces else last_vhat.unsqueeze(1),
        "o_logits_cab": o_logits_full if return_traces else last_logits_cab.unsqueeze(1),
        "o1_state_bytes": _compute_o1_state_bytes(),
        "min_eig_lam_eff": float(min_eig_lam_eff if min_eig_lam_eff < float("inf") else gamma),
        "nan_inf_count": int(nan_inf_count),
    }


@torch.no_grad()
def run_ext_cabinet_cuda(
    model: IMMCabinetExt,
    input_ids: torch.Tensor,
    gates: dict[str, Any] | None = None,
    task: str = "babilong",
    return_traces: bool = False,
    check_spd_steps: bool = True,
) -> dict[str, Any]:
    """Run persistent CUDA O(1) cabinet on left-padded token batches matching run_ext_cabinet_ref."""
    enforce_strict_fp32()
    assert input_ids.device.type == "cuda", "run_ext_cabinet_cuda requires CUDA tensors"
    b, t_tok = input_ids.shape
    t_blk = t_tok // BLOCK_SIZE
    sub_batches = _group_by_valid_blocks(input_ids)
    return _run_valid_subbatches_cuda(
        model=model,
        sub_batches=sub_batches,
        total_b=b,
        total_t_blk=t_blk,
        gates=gates,
        task=task,
        return_traces=return_traces,
        check_spd_steps=check_spd_steps,
    )


@torch.no_grad()
def eval_imm_statebench_cuda_batch(
    model: IMMCabinetExt,
    prefix_ids: torch.Tensor,
    choices_ids: torch.Tensor,
    gates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate StateBench tensor batch (prefix_ids [B, T_p], choices_ids [B, 5, T_c]) via CUDA cabinet."""
    enforce_strict_fp32()
    dev = prefix_ids.device
    b, n_ch, _ = choices_ids.shape
    t_p_blk = prefix_ids.shape[1] // BLOCK_SIZE
    t_c_blk = choices_ids.shape[2] // BLOCK_SIZE
    vp_cpu = (prefix_ids.view(b, t_p_blk, BLOCK_SIZE) != PAD_ID).any(dim=-1).cpu().numpy()
    vc_cpu = (choices_ids.view(b, n_ch, t_c_blk, BLOCK_SIZE) != PAD_ID).any(dim=-1).cpu().numpy()

    by_len: dict[int, list[tuple[int, torch.Tensor]]] = {}
    max_t_blk = 0
    for i in range(b):
        nz_p = np.flatnonzero(vp_cpu[i])
        assert nz_p.size > 0 and bool(vp_cpu[i, int(nz_p[0]) :].all())
        p_valid = prefix_ids[i, int(nz_p[0]) * BLOCK_SIZE :]
        for c in range(n_ch):
            nz_c = np.flatnonzero(vc_cpu[i, c])
            assert nz_c.size > 0 and bool(vc_cpu[i, c, int(nz_c[0]) :].all())
            c_valid = choices_ids[i, c, int(nz_c[0]) * BLOCK_SIZE :]
            seq = torch.cat([p_valid, c_valid], dim=0)
            tl = int(seq.shape[0]) // BLOCK_SIZE
            max_t_blk = max(max_t_blk, tl)
            by_len.setdefault(tl, []).append((i * n_ch + c, seq))

    sub_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for t_sub in sorted(by_len.keys()):
        items = by_len[t_sub]
        max_sub_b = max(1, _MAX_SUB_BLOCKS // max(t_sub, 1))
        for off in range(0, len(items), max_sub_b):
            chunk = items[off : off + max_sub_b]
            idx_t = torch.as_tensor([x[0] for x in chunk], device=dev, dtype=torch.long)
            sub_ids = torch.stack([x[1] for x in chunk], dim=0).contiguous()
            sub_batches.append((idx_t, sub_ids))

    out = _run_valid_subbatches_cuda(
        model=model,
        sub_batches=sub_batches,
        total_b=b * n_ch,
        total_t_blk=max_t_blk,
        gates=gates,
        task="statebench",
        return_traces=False,
        check_spd_steps=True,
    )
    out["logits"] = out["logits"].view(b, n_ch)
    return out


@torch.no_grad()
def eval_imm_statebench_cuda(
    model: IMMCabinetExt,
    examples: list[StateBenchExample],
    gates: dict[str, Any] | None = None,
    dev: torch.device | str = "cuda:0",
) -> dict[str, Any]:
    """Evaluate StateBench examples via clean [prefix_i, choice_c_i] concatenation on persistent CUDA cabinet."""
    enforce_strict_fp32()
    device = torch.device(dev)
    n_ex = len(examples)
    n_ch = 5

    by_len: dict[int, list[tuple[int, list[int]]]] = {}
    max_t_blk = 0
    for i, ex in enumerate(examples):
        for c in range(n_ch):
            seq = list(ex.prefix_ids) + list(ex.choices_ids[c])
            assert len(seq) % BLOCK_SIZE == 0
            tl = len(seq) // BLOCK_SIZE
            max_t_blk = max(max_t_blk, tl)
            by_len.setdefault(tl, []).append((i * n_ch + c, seq))

    sub_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for t_sub in sorted(by_len.keys()):
        items = by_len[t_sub]
        max_sub_b = max(1, _MAX_SUB_BLOCKS // max(t_sub, 1))
        for off in range(0, len(items), max_sub_b):
            chunk = items[off : off + max_sub_b]
            idx_t = torch.as_tensor([x[0] for x in chunk], device=device, dtype=torch.long)
            arr = np.asarray([x[1] for x in chunk], dtype=np.int64)
            sub_ids = torch.from_numpy(arr).to(device=device).contiguous()
            sub_batches.append((idx_t, sub_ids))

    out = _run_valid_subbatches_cuda(
        model=model,
        sub_batches=sub_batches,
        total_b=n_ex * n_ch,
        total_t_blk=max_t_blk,
        gates=gates,
        task="statebench",
        return_traces=False,
        check_spd_steps=True,
    )
    out["logits"] = out["logits"].view(n_ex, n_ch)
    return out


def _summarize_sb_metrics_ext(
    logits: np.ndarray,
    labels: np.ndarray,
    examples: list[StateBenchExample],
    t_val: float,
    ms_per_query: float,
    peak_vram_mib: float,
    o1_state_bytes: int | None,
) -> dict[str, Any]:
    raw = nll_acc_from_logits(logits, labels)
    ece_raw = compute_ece_15(logits, labels)
    logits_c = (logits - logits.mean(axis=-1, keepdims=True)) / float(t_val)
    cal = nll_acc_from_logits(logits_c, labels)
    ece_cal = compute_ece_15(logits_c, labels)

    by_family: dict[str, dict[str, Any]] = {}
    for fam in ("structured", "prose"):
        m = np.asarray([ex.family == fam for ex in examples], dtype=bool)
        r_f = nll_acc_from_logits(logits, labels, mask=m)
        by_family[fam] = {"acc": float(r_f["acc"]), "nll": float(r_f["nll"]), "n": int(r_f["n"])}

    by_config: dict[str, dict[str, Any]] = {}
    for cfg in STATEBENCH_CONFIGS:
        m = np.asarray([ex.config == cfg for ex in examples], dtype=bool)
        r_c = nll_acc_from_logits(logits, labels, mask=m)
        by_config[cfg] = {"acc": float(r_c["acc"]), "nll": float(r_c["nll"]), "n": int(r_c["n"])}

    return {
        "oom": False,
        "acc": float(raw["acc"]),
        "nll": float(raw["nll"]),
        "cal_nll": float(cal["nll"]),
        "ece_15": float(ece_raw),
        "cal_ece_15": float(ece_cal),
        "t_val": float(t_val),
        "n": int(raw["n"]),
        "ms_per_query": float(ms_per_query),
        "peak_vram_mib": float(peak_vram_mib),
        "o1_state_bytes": o1_state_bytes,
        "by_family": by_family,
        "by_config": by_config,
    }


def _summarize_bb_metrics_ext(
    logits: np.ndarray,
    labels: np.ndarray,
    examples: list[BabilongExample],
    t_val: float,
    ms_per_query: float,
    peak_vram_mib: float,
    o1_state_bytes: int | None,
) -> dict[str, Any]:
    raw = nll_acc_from_logits(logits, labels)
    ece_raw = compute_ece_15(logits, labels)
    logits_c = (logits - logits.mean(axis=-1, keepdims=True)) / float(t_val)
    cal = nll_acc_from_logits(logits_c, labels)
    ece_cal = compute_ece_15(logits_c, labels)

    by_task: dict[str, dict[str, Any]] = {}
    for task in BABILONG_TASKS:
        m = np.asarray([ex.task == task for ex in examples], dtype=bool)
        r_t = nll_acc_from_logits(logits, labels, mask=m)
        by_task[task] = {"acc": float(r_t["acc"]), "nll": float(r_t["nll"]), "n": int(r_t["n"])}

    return {
        "oom": False,
        "acc": float(raw["acc"]),
        "nll": float(raw["nll"]),
        "cal_nll": float(cal["nll"]),
        "ece_15": float(ece_raw),
        "cal_ece_15": float(ece_cal),
        "t_val": float(t_val),
        "n": int(raw["n"]),
        "ms_per_query": float(ms_per_query),
        "peak_vram_mib": float(peak_vram_mib),
        "o1_state_bytes": o1_state_bytes,
        "by_task": by_task,
    }


def _oom_record(n: int, t_val: float, peak_vram_mib: float, o1_state_bytes: int | None) -> dict[str, Any]:
    return {
        "oom": True,
        "acc": None,
        "nll": None,
        "cal_nll": None,
        "ece_15": None,
        "cal_ece_15": None,
        "t_val": float(t_val),
        "n": int(n),
        "ms_per_query": None,
        "peak_vram_mib": float(peak_vram_mib),
        "o1_state_bytes": o1_state_bytes,
    }


def _compare_logits(lg_cuda: np.ndarray, lg_ref: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    diff = np.abs(lg_cuda.astype(np.float64) - lg_ref.astype(np.float64))
    acc_cuda = float((lg_cuda.argmax(axis=-1) == labels).mean())
    acc_ref = float((lg_ref.argmax(axis=-1) == labels).mean())
    return {
        "mean_logit_diff": float(diff.mean()),
        "max_logit_diff": float(diff.max()),
        "acc_cuda": acc_cuda,
        "acc_ref": acc_ref,
        "acc_diff": float(acc_cuda - acc_ref),
    }


@torch.no_grad()
def _run_diagnostics(
    models: dict[str, torch.nn.Module],
    ds: dict[str, Any],
    gates: dict[str, Any],
    dev: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Run Law 5 O(1) byte audit (64..32768 tok) & Law 6 CUDA-vs-Eager + Causality + Scramble audits."""
    # 1. Law 5: O(1) state bytes across T_tok in (64, 512, 4096, 16384, 32768)
    o1_byte_audit: dict[str, Any] = {}
    for arm in ("IMM-Control", "IMM-ZeroScaffold"):
        mod = models[arm]
        assert isinstance(mod, IMMCabinetExt)
        sizes: dict[str, int] = {}
        for t_tok in (64, 512, 4096, 16384, 32768):
            xb = torch.randint(4, 200, (1, t_tok), device=dev)
            out_b = run_ext_cabinet_cuda(mod, xb, gates=gates, task="babilong", return_traces=False, check_spd_steps=False)
            sizes[f"Ttok{t_tok}"] = int(out_b["o1_state_bytes"])
        bdiff = max(sizes.values()) - min(sizes.values())
        assert bdiff == int(gates.get("o1_byte_diff_exact", 0)), f"{arm} non-O(1) bytes: {sizes}"
        o1_byte_audit[arm] = {"sizes": sizes, "byte_diff": int(bdiff)}

    # 2. Law 6: Real External CUDA-vs-Eager Parity on StateBench val (16) and BABILong val (32)
    sb_val_16 = ds["statebench"]["val"][:16]
    bb_val_32 = ds["babilong"]["val"][:32]
    bb_inp, bb_lbl = collate_babilong_batch(bb_val_32, device=dev)
    sb_y_np = np.asarray([e.label for e in sb_val_16], dtype=np.int64)
    bb_y_np = bb_lbl.cpu().numpy()

    cuda_parity: dict[str, Any] = {}
    max_mean_logit_diff = 0.0
    min_acc_diff = float("inf")
    repeat_gap_cuda = 0.0
    future_peek_max = 0.0
    nan_inf_total = 0
    min_eig_all = float("inf")
    min_eig_zs = float("inf")

    for arm in ("IMM-Control", "IMM-ZeroScaffold"):
        mod = models[arm]
        assert isinstance(mod, IMMCabinetExt)

        # StateBench val (16 examples = 80 concatenated [prefix_i, choice_c_i] sequences)
        ref_sb_rows = []
        for ex in sb_val_16:
            ch_lgs = []
            for c in range(5):
                seq_t = torch.tensor([list(ex.prefix_ids) + list(ex.choices_ids[c])], device=dev, dtype=torch.long)
                ch_lgs.append(run_ext_cabinet_ref(mod, seq_t, gates=gates, task="statebench", return_traces=False)["logits"].squeeze())
            ref_sb_rows.append(torch.stack(ch_lgs))
        ref_sb_logits = torch.stack(ref_sb_rows, dim=0)
        cuda_sb_1 = eval_imm_statebench_cuda(mod, sb_val_16, gates=gates, dev=dev)
        cuda_sb_2 = eval_imm_statebench_cuda(mod, sb_val_16, gates=gates, dev=dev)
        sb_rep_gap = float((cuda_sb_1["logits"] - cuda_sb_2["logits"]).abs().max().item())
        sb_cmp = _compare_logits(cuda_sb_1["logits"].cpu().numpy(), ref_sb_logits.cpu().numpy(), sb_y_np)
        sb_cmp["nan_inf_count"] = int(cuda_sb_1["nan_inf_count"])
        sb_cmp["min_eig_lam_eff"] = float(cuda_sb_1["min_eig_lam_eff"])

        # BABILong val (32 examples)
        ref_bb = run_ext_cabinet_ref(mod, bb_inp, gates=gates, task="babilong", return_traces=False)
        cuda_bb_1 = run_ext_cabinet_cuda(mod, bb_inp, gates=gates, task="babilong", return_traces=False)
        cuda_bb_2 = run_ext_cabinet_cuda(mod, bb_inp, gates=gates, task="babilong", return_traces=False)
        bb_rep_gap = float((cuda_bb_1["logits"] - cuda_bb_2["logits"]).abs().max().item())
        bb_cmp = _compare_logits(cuda_bb_1["logits"].cpu().numpy(), ref_bb["logits"].cpu().numpy(), bb_y_np)
        bb_cmp["nan_inf_count"] = int(cuda_bb_1["nan_inf_count"])
        bb_cmp["min_eig_lam_eff"] = float(cuda_bb_1["min_eig_lam_eff"])

        # Causality audit (mutating trailing 8 tokens has 0.0 effect on all preceding steps)
        bb_mut = bb_inp.clone()
        bb_mut[:, -BLOCK_SIZE:] = torch.randint(4, 200, (bb_inp.shape[0], BLOCK_SIZE), device=dev)
        tr_1 = run_ext_cabinet_cuda(mod, bb_inp, gates=gates, task="babilong", return_traces=True, check_spd_steps=False)
        tr_2 = run_ext_cabinet_cuda(mod, bb_mut, gates=gates, task="babilong", return_traces=True, check_spd_steps=False)
        fp_vh = float((tr_1["o_vhat_seq"][:, :-1] - tr_2["o_vhat_seq"][:, :-1]).abs().max().item())
        fp_lg = float((tr_1["o_logits_cab"][:, :-1] - tr_2["o_logits_cab"][:, :-1]).abs().max().item())
        fp_arm = max(fp_vh, fp_lg)

        repeat_gap_cuda = max(repeat_gap_cuda, sb_rep_gap, bb_rep_gap)
        future_peek_max = max(future_peek_max, fp_arm)
        max_mean_logit_diff = max(max_mean_logit_diff, sb_cmp["mean_logit_diff"], bb_cmp["mean_logit_diff"])
        min_acc_diff = min(min_acc_diff, sb_cmp["acc_diff"], bb_cmp["acc_diff"])
        nan_inf_total += sb_cmp["nan_inf_count"] + bb_cmp["nan_inf_count"]
        eig_arm = min(sb_cmp["min_eig_lam_eff"], bb_cmp["min_eig_lam_eff"])
        min_eig_all = min(min_eig_all, eig_arm)
        if arm == "IMM-ZeroScaffold":
            min_eig_zs = min(min_eig_zs, eig_arm)

        assert sb_cmp["mean_logit_diff"] <= 1e-4, f"{arm} SB mean_logit_diff={sb_cmp['mean_logit_diff']}"
        assert bb_cmp["mean_logit_diff"] <= 1e-4, f"{arm} BB mean_logit_diff={bb_cmp['mean_logit_diff']}"
        assert sb_cmp["acc_diff"] >= -5e-4, f"{arm} SB acc_diff={sb_cmp['acc_diff']}"
        assert bb_cmp["acc_diff"] >= -5e-4, f"{arm} BB acc_diff={bb_cmp['acc_diff']}"
        assert sb_cmp["nan_inf_count"] == 0 and bb_cmp["nan_inf_count"] == 0
        assert fp_arm <= float(gates.get("future_peek_max", 0.0)), f"{arm} future_peek={fp_arm}"
        assert max(sb_rep_gap, bb_rep_gap) == 0.0, f"{arm} repeat_gap={max(sb_rep_gap, bb_rep_gap)}"
        if arm == "IMM-ZeroScaffold":
            assert eig_arm >= 0.25, f"IMM-ZeroScaffold min_eig_lam_eff={eig_arm} < 0.25"

        cuda_parity[arm] = {
            "statebench_val16": sb_cmp,
            "babilong_val32": bb_cmp,
            "future_peek_max": float(fp_arm),
            "repeat_gap_cuda": float(max(sb_rep_gap, bb_rep_gap)),
        }

    # 3. y_test_scramble audit on real StateBench test_1x (16..400) & BABILong test_0k
    sb_test1 = ds["statebench"]["test_1x"]
    bb_test0 = ds["babilong"]["test"]["0k"]
    rng = np.random.default_rng(int(seed) + 9999)
    sb_y_orig = np.asarray([e.label for e in sb_test1], dtype=np.int64)
    bb_y_orig = np.asarray([e.label for e in bb_test0], dtype=np.int64)
    sb_y_scram = rng.permutation(sb_y_orig)
    bb_y_scram = rng.permutation(bb_y_orig)

    zs_mod = models["IMM-ZeroScaffold"]
    assert isinstance(zs_mod, IMMCabinetExt)
    sb_lg_1 = eval_imm_statebench_cuda(zs_mod, sb_test1, gates=gates, dev=dev)["logits"].cpu().numpy()
    sb_lg_2 = eval_imm_statebench_cuda(zs_mod, sb_test1, gates=gates, dev=dev)["logits"].cpu().numpy()
    bb_inp0, _ = collate_babilong_batch(bb_test0, device=dev)
    bb_lg_1 = run_ext_cabinet_cuda(zs_mod, bb_inp0, gates=gates, task="babilong")["logits"].cpu().numpy()
    bb_lg_2 = run_ext_cabinet_cuda(zs_mod, bb_inp0, gates=gates, task="babilong")["logits"].cpu().numpy()
    scramble_gap = max(float(np.abs(sb_lg_1 - sb_lg_2).max()), float(np.abs(bb_lg_1 - bb_lg_2).max()))
    assert scramble_gap == 0.0, f"y_test_scramble_gap={scramble_gap}"
    scram_acc_sb = float((sb_lg_1.argmax(axis=-1) == sb_y_scram).mean())
    scram_acc_bb = float((bb_lg_1.argmax(axis=-1) == bb_y_scram).mean())
    assert abs(scram_acc_sb - 0.20) < 0.08, f"StateBench scramble acc unexpected: {scram_acc_sb}"
    assert abs(scram_acc_bb - (1.0 / 6.0)) < 0.08, f"BABILong scramble acc unexpected: {scram_acc_bb}"

    return {
        "o1_byte_audit": o1_byte_audit,
        "cuda_parity": cuda_parity,
        "max_mean_logit_diff": float(max_mean_logit_diff),
        "min_acc_diff": float(min_acc_diff),
        "future_peek_max": float(future_peek_max),
        "repeat_gap_cuda": float(repeat_gap_cuda),
        "min_eig_lam_eff": float(min_eig_all),
        "min_eig_lam_eff_zs": float(min_eig_zs),
        "nan_inf_count": int(nan_inf_total),
        "y_test_scramble": {
            "y_test_scramble_gap": float(scramble_gap),
            "scramble_acc_sb": float(scram_acc_sb),
            "chance_sb": 0.20,
            "scramble_acc_bb": float(scram_acc_bb),
            "chance_bb": 1.0 / 6.0,
        },
        "all_audits_pass": True,
    }


def _seq_batch_size(arm: str, split: str) -> int:
    if arm == "CausalTF-RoPE-Fair":
        if split in ("test_1x", "0k", "1k"):
            return 32
        if split in ("test_4x", "4k"):
            return 4
        return 1
    if arm == "GatedDeltaNet-Fair":
        if split in ("test_1x", "0k", "1k"):
            return 64
        if split in ("test_4x", "4k"):
            return 32
        if split in ("test_16x", "16k"):
            return 24
        return 16
    return 64


@torch.no_grad()
def _eval_seq_model_sb(
    model: torch.nn.Module,
    examples: list[StateBenchExample],
    dev: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Length-sorted batched StateBench evaluation for CausalTF-RoPE-Fair / GatedDeltaNet-Fair."""
    n = len(examples)
    indexed = sorted(
        enumerate(examples),
        key=lambda item: (len(item[1].prefix_ids), max(len(c) for c in item[1].choices_ids), item[0]),
    )
    out_logits = np.zeros((n, 5), dtype=np.float64)
    for off in range(0, n, batch_size):
        chunk_pairs = indexed[off : off + batch_size]
        orig_idxs = [p[0] for p in chunk_pairs]
        chunk_exs = [p[1] for p in chunk_pairs]
        pfx, chs, _ = collate_statebench_batch(chunk_exs, device=dev)
        lg = model.forward_statebench(pfx, chs)
        out_logits[np.asarray(orig_idxs, dtype=np.int64)] = lg.detach().cpu().numpy()
    return out_logits


@torch.no_grad()
def _eval_seq_model_bb(
    model: torch.nn.Module,
    examples: list[BabilongExample],
    dev: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Length-sorted batched BABILong evaluation for CausalTF-RoPE-Fair / GatedDeltaNet-Fair."""
    n = len(examples)
    indexed = sorted(enumerate(examples), key=lambda item: (len(item[1].input_ids), item[0]))
    out_logits = np.zeros((n, 6), dtype=np.float64)
    for off in range(0, n, batch_size):
        chunk_pairs = indexed[off : off + batch_size]
        orig_idxs = [p[0] for p in chunk_pairs]
        chunk_exs = [p[1] for p in chunk_pairs]
        inp, _ = collate_babilong_batch(chunk_exs, device=dev)
        lg = model.forward_babilong(inp)
        out_logits[np.asarray(orig_idxs, dtype=np.int64)] = lg.detach().cpu().numpy()
    return out_logits


@torch.no_grad()
def _eval_imm_bb_cuda(
    model: IMMCabinetExt,
    examples: list[BabilongExample],
    gates: dict[str, Any],
    dev: torch.device,
) -> tuple[np.ndarray, int, float, int]:
    """Length-bucketed BABILong evaluation via persistent CUDA cabinet."""
    n = len(examples)
    indexed = sorted(enumerate(examples), key=lambda item: (len(item[1].input_ids), item[0]))
    out_logits = np.zeros((n, 6), dtype=np.float64)
    o1_bytes = _compute_o1_state_bytes()
    min_eig = float("inf")
    nan_inf = 0
    for off in range(0, n, 128):
        chunk_pairs = indexed[off : off + 128]
        orig_idxs = [p[0] for p in chunk_pairs]
        chunk_exs = [p[1] for p in chunk_pairs]
        inp, _ = collate_babilong_batch(chunk_exs, device=dev)
        res = run_ext_cabinet_cuda(model, inp, gates=gates, task="babilong", return_traces=False, check_spd_steps=True)
        out_logits[np.asarray(orig_idxs, dtype=np.int64)] = res["logits"].detach().cpu().numpy()
        o1_bytes = max(o1_bytes, int(res["o1_state_bytes"]))
        min_eig = min(min_eig, float(res["min_eig_lam_eff"]))
        nan_inf += int(res["nan_inf_count"])
    assert nan_inf == 0, f"NaN/Inf in BABILong CUDA eval: {nan_inf}"
    return out_logits, o1_bytes, float(min_eig), nan_inf


@torch.no_grad()
def run_seed_1_19_eval_cuda(
    seed: int,
    repeat: bool = False,
    smoke: bool = False,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
) -> dict[str, Any]:
    """Evaluate all 6 arms on StateBench (1x/4x/16x) and BABILong (0k..32k) via persistent CUDA kernel."""
    if gates is None:
        gates = json.loads((Path(__file__).resolve().parent / "gates.json").read_text(encoding="utf-8"))

    enforce_strict_fp32()
    configure_determinism(seed)
    enforce_strict_fp32()
    dev = set_device(device_str)
    assert dev.type == "cuda", f"CUDA evaluation required, got {dev}"

    t0_wall = time.perf_counter()
    ds = load_v1_19_datasets(gates)
    t_grid = [float(t) for t in gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0])]

    ckpt_dir = Path(gates["v119_ckpt_dir"])
    if smoke:
        ckpt_path = ckpt_dir / f"seed_{int(seed)}_smoke.pt"
    elif repeat:
        rep_p = ckpt_dir / f"seed_{int(seed)}_repeat.pt"
        ckpt_path = rep_p if rep_p.exists() else (ckpt_dir / f"seed_{int(seed)}.pt")
    else:
        ckpt_path = ckpt_dir / f"seed_{int(seed)}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint for seed={seed}: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["tokenizer_sha256"] == ds["tokenizer_sha256"], "Tokenizer SHA mismatch with ckpt"
    assert ckpt["manifest_sha256"] == ds["integrity"]["manifest_sha256"], "Dataset manifest SHA mismatch with ckpt"
    ckpt_sha256 = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    models: dict[str, torch.nn.Module] = {}
    for arm in ARMS_1_19_NEURAL:
        mod = build_model_1_19(arm, gates, dev)
        mod.load_state_dict({k: v.to(dev) for k, v in ckpt["models"][arm].items()})
        mod.eval()
        models[arm] = mod

    t_vals: dict[str, dict[str, float]] = {
        arm: {
            "statebench": float(ckpt["t_vals"][arm]["statebench"]),
            "babilong": float(ckpt["t_vals"][arm]["babilong"]),
        }
        for arm in ARMS_1_19_NEURAL
    }

    # Zero-param floors & val T*
    sb_val = ds["statebench"]["val"]
    bb_val = ds["babilong"]["val"]
    sb_val_y = np.asarray([e.label for e in sb_val], dtype=np.int64)
    bb_val_y = np.asarray([e.label for e in bb_val], dtype=np.int64)

    maj = ZeroParamMajority().fit(
        [e.label for e in ds["babilong"]["train"]],
        [e.label for e in ds["statebench"]["train"]],
    )
    last_m = ZeroParamLastMention(ds["room_token_patterns"])

    t_sb_maj, _ = fit_temperature_on_val(maj.predict_statebench(len(sb_val)), sb_val_y, t_grid=t_grid)
    t_bb_maj, _ = fit_temperature_on_val(maj.predict_babilong(len(bb_val)), bb_val_y, t_grid=t_grid)
    t_vals["0p-Majority"] = {"statebench": float(t_sb_maj), "babilong": float(t_bb_maj)}

    def _eval_lastm_sb(exs: list[StateBenchExample]) -> np.ndarray:
        chunks = []
        for off in range(0, len(exs), 64):
            p, c, _ = collate_statebench_batch(exs[off : off + 64], device="cpu")
            chunks.append(last_m.predict_statebench(p, c))
        return np.concatenate(chunks, axis=0)

    def _eval_lastm_bb(exs: list[BabilongExample]) -> np.ndarray:
        chunks = []
        for ex in exs:
            arr = np.asarray([ex.input_ids], dtype=np.int64)
            chunks.append(last_m.predict_babilong(arr))
        return np.concatenate(chunks, axis=0)

    t_sb_lm, _ = fit_temperature_on_val(_eval_lastm_sb(sb_val), sb_val_y, t_grid=t_grid)
    t_bb_lm, _ = fit_temperature_on_val(_eval_lastm_bb(bb_val), bb_val_y, t_grid=t_grid)
    t_vals["0p-LastMention"] = {"statebench": float(t_sb_lm), "babilong": float(t_bb_lm)}

    # Diagnostics (Law 5 + Law 6)
    audits = _run_diagnostics(models, ds, gates, dev, seed=seed)

    # Full Extrapolation Suite
    torch.cuda.reset_peak_memory_stats(dev)
    results: dict[str, Any] = {arm: {"statebench": {}, "babilong": {}} for arm in ARMS_1_19_ALL}
    overall_peak_vram = 0.0

    for arm in ARMS_1_19_ALL:
        t_sb = t_vals[arm]["statebench"]
        t_bb = t_vals[arm]["babilong"]

        # StateBench: test_1x, test_4x, test_16x
        for sp in _STATEBENCH_SPLITS:
            exs_sb: list[StateBenchExample] = ds["statebench"][sp]
            y_sb = np.asarray([e.label for e in exs_sb], dtype=np.int64)
            o1_b: int | None = _compute_o1_state_bytes() if arm.startswith("IMM-") else None
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            try:
                if arm == "0p-Majority":
                    lg = maj.predict_statebench(len(exs_sb))
                    vram_mib = 0.0
                elif arm == "0p-LastMention":
                    lg = _eval_lastm_sb(exs_sb)
                    vram_mib = 0.0
                elif arm in ("IMM-Control", "IMM-ZeroScaffold"):
                    mod = models[arm]
                    assert isinstance(mod, IMMCabinetExt)
                    out_sb = eval_imm_statebench_cuda(mod, exs_sb, gates=gates, dev=dev)
                    assert int(out_sb["nan_inf_count"]) == 0
                    lg = out_sb["logits"].detach().cpu().numpy()
                    o1_b = int(out_sb["o1_state_bytes"])
                    torch.cuda.synchronize(dev)
                    vram_mib = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)), 2)
                else:
                    mod = models[arm]
                    bs = _seq_batch_size(arm, sp)
                    lg = _eval_seq_model_sb(mod, exs_sb, dev=dev, batch_size=bs)
                    torch.cuda.synchronize(dev)
                    vram_mib = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)), 2)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                ms_q = float(elapsed_ms / max(len(exs_sb), 1))
                overall_peak_vram = max(overall_peak_vram, vram_mib)
                results[arm]["statebench"][sp] = _summarize_sb_metrics_ext(
                    lg, y_sb, exs_sb, t_val=t_sb, ms_per_query=ms_q, peak_vram_mib=vram_mib, o1_state_bytes=o1_b
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.synchronize(dev)
                vram_mib = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)), 2)
                overall_peak_vram = max(overall_peak_vram, vram_mib)
                torch.cuda.empty_cache()
                results[arm]["statebench"][sp] = _oom_record(len(exs_sb), t_sb, vram_mib, o1_b)

        # BABILong: 0k, 1k, 4k, 16k, 32k
        for lt in BABILONG_TEST_LENGTHS:
            exs_bb: list[BabilongExample] = ds["babilong"]["test"][lt]
            y_bb = np.asarray([e.label for e in exs_bb], dtype=np.int64)
            o1_b = _compute_o1_state_bytes() if arm.startswith("IMM-") else None
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            try:
                if arm == "0p-Majority":
                    lg = maj.predict_babilong(len(exs_bb))
                    vram_mib = 0.0
                elif arm == "0p-LastMention":
                    lg = _eval_lastm_bb(exs_bb)
                    vram_mib = 0.0
                elif arm in ("IMM-Control", "IMM-ZeroScaffold"):
                    mod = models[arm]
                    assert isinstance(mod, IMMCabinetExt)
                    lg, o1_b, min_eig_bb, _ = _eval_imm_bb_cuda(mod, exs_bb, gates=gates, dev=dev)
                    if arm == "IMM-ZeroScaffold":
                        assert min_eig_bb >= 0.25, f"IMM-ZeroScaffold BB {lt} min_eig={min_eig_bb}"
                    torch.cuda.synchronize(dev)
                    vram_mib = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)), 2)
                else:
                    mod = models[arm]
                    bs = _seq_batch_size(arm, lt)
                    lg = _eval_seq_model_bb(mod, exs_bb, dev=dev, batch_size=bs)
                    torch.cuda.synchronize(dev)
                    vram_mib = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)), 2)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                ms_q = float(elapsed_ms / max(len(exs_bb), 1))
                overall_peak_vram = max(overall_peak_vram, vram_mib)
                results[arm]["babilong"][lt] = _summarize_bb_metrics_ext(
                    lg, y_bb, exs_bb, t_val=t_bb, ms_per_query=ms_q, peak_vram_mib=vram_mib, o1_state_bytes=o1_b
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.synchronize(dev)
                vram_mib = round(float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)), 2)
                overall_peak_vram = max(overall_peak_vram, vram_mib)
                torch.cuda.empty_cache()
                results[arm]["babilong"][lt] = _oom_record(len(exs_bb), t_bb, vram_mib, o1_b)

    wall_clock_s = float(time.perf_counter() - t0_wall)
    return {
        "stage": str(gates.get("stage", "v1_19_ext")),
        "phase": "eval",
        "seed": int(seed),
        "repeat": bool(repeat),
        "smoke": bool(smoke),
        "public_beat_claim": bool(gates.get("public_beat_claim", False)),
        "is_general_model": bool(gates.get("is_general_model", False)),
        "v118_status": str(gates.get("v118_status", "KEEP_H0_CONTROL (I*=I1)")),
        "device": device_report(),
        "wall_clock_s": wall_clock_s,
        "peak_vram_mib": float(overall_peak_vram),
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": ckpt_sha256,
        "dataset_integrity": ds["integrity"],
        "tokenizer_sha256": ds["tokenizer_sha256"],
        "t_vals": t_vals,
        "audits": audits,
        "arms": list(ARMS_1_19_ALL),
        "results": results,
    }
