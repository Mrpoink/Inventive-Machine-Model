"""Standing 1.11 Inference Manager (Q_out CUSUM, HardChi2, Online-EM 12-in-8, W_assoc, HybridKV, BayesCal-Dir) & X-Ray."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from imm_v1_11_1_stress.models import D_STATE, N_STATES
from imm_v1_11_1_stress.stats_utils import bayescal_dir_logits, compute_ece_15, nll_acc_from_logits
from imm_v1_11_1_stress.worlds_stress import N_HANDLES, TOK_HANDLE_START, TOK_IT, TOK_OBS

TOK_ENT_ID = 3


def parse_surface_stream(stream_cpu: np.ndarray) -> dict[str, Any]:
    """Extract purely surface token facts (zero oracle metadata)."""
    b, t_len, l_len = stream_cpu.shape
    h_end = TOK_HANDLE_START + N_HANDLES
    has_obs = (stream_cpu == TOK_OBS).any(axis=-1)
    has_it = (stream_cpu == TOK_IT).any(axis=-1)
    primary_h = np.full((b, t_len), -1, dtype=np.int64)
    clause_hs: list[list[list[int]]] = [[[] for _ in range(t_len)] for _ in range(b)]

    for bi in range(b):
        for t in range(t_len):
            row = stream_cpu[bi, t]
            hs: list[int] = []
            prim = -1
            for idx_tok in range(l_len):
                tok = int(row[idx_tok])
                if TOK_HANDLE_START <= tok < h_end:
                    hid = tok - TOK_HANDLE_START
                    if hid not in hs:
                        hs.append(hid)
                    if prim < 0 and idx_tok > 0 and int(row[idx_tok - 1]) == TOK_ENT_ID:
                        prim = hid
            if prim < 0 and hs:
                prim = hs[0]
            primary_h[bi, t] = prim
            clause_hs[bi][t] = hs

    return {
        "has_obs": has_obs,
        "has_it": has_it,
        "primary_h": primary_h,
        "clause_hs": clause_hs,
    }


@torch.no_grad()
def calibrate_qout_noise_scale(
    model: Any,
    val_s1_in: dict[str, Any],
    gamma: float = 0.3,
) -> dict[str, Any]:
    """Calibrate Q_out readout-subspace basis and noise scale on Val S1."""
    w_out = model.readout.weight.detach().to(dtype=torch.float32)  # [8, 32]
    q_out, _ = torch.linalg.qr(w_out.T)  # [32, 8]
    p_out = q_out.T  # [8, 32]
    v_seq, _, v0, alpha_seq, q_stages = model.encode_stream_features(val_s1_in["stream_tokens"])
    cont = (~val_s1_in["reset_mask"][:, 1:]) & torch.tensor(
        parse_surface_stream(val_s1_in["stream_tokens"].cpu().numpy())["has_obs"][:, 1:],
        device=v_seq.device,
    )
    # Use neutral m=0 residuals to estimate baseline variance floor cleanly
    v_pred0, _ = model.apply_stages_and_jacobian(
        v0[:, :-1], alpha_seq[:, :-1], torch.zeros(v0.shape[0], model.k_stages, device=v0.device), q_stages
    )
    err = (v_seq[:, 1:] - v_pred0) @ p_out.T  # [B, T-1, 8]
    sq = (err[cont] ** 2).mean().item() if cont.any() else 1.0
    return {"p_out": p_out, "sigma2_8": max(float(sq) * 0.25, 1e-3)}


@torch.no_grad()
def run_v111_manager(
    model: Any,
    inputs: dict[str, Any],
    qout_stats: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run causal 1.11 inference manager over a stress split (zero oracle metadata)."""
    stream_tokens = inputs["stream_tokens"]
    reset_mask = inputs["reset_mask"]
    dev = stream_tokens.device
    dtype = torch.float32
    b, t_len, _ = stream_tokens.shape
    k_stages = int(model.k_stages)
    k_cab = int(cfg.get("k_cab", 8))

    gamma = float(cfg.get("gamma", 0.3))
    damping = float(cfg.get("damping", 0.02))
    n_iters = int(cfg.get("n_iters", 4))
    n_starts = int(cfg.get("n_starts", 4))

    use_cusum = bool(cfg.get("use_cusum", True))
    cusum_k = float(cfg.get("cusum_k", 4.0))
    cusum_h = float(cfg.get("cusum_h", 10.0))
    use_hard_chi2 = bool(cfg.get("use_hard_chi2", True))
    chi2_hi = float(cfg.get("chi2_hi", 24.0))
    use_online_em = bool(cfg.get("use_online_em", True))
    use_w_assoc = bool(cfg.get("use_w_assoc", True))
    gamma_recon = float(cfg.get("gamma_recon", 1.0)) if use_w_assoc else 0.0
    use_bayescal = bool(cfg.get("use_bayescal", True))
    t_val = float(cfg.get("t_val", 1.0))
    kappa = float(cfg.get("kappa", 0.5)) if use_bayescal else 0.0
    use_kv_head = bool(cfg.get("use_kv_head", True))

    p_out = qout_stats["p_out"].to(device=dev, dtype=dtype)  # [8, 32]
    sig2_8 = float(qout_stats["sigma2_8"])
    eye_k = torch.eye(k_stages, device=dev, dtype=dtype)
    eye_8 = torch.eye(N_STATES, device=dev, dtype=dtype)
    p_ctx = torch.zeros(k_stages, device=dev, dtype=dtype)
    p_ctx[4:6] = 1.0

    v_seq, u_seq = model.encode_dual(stream_tokens)
    a0_seq, alpha_seq, q_stages = model.base_and_stages(u_seq)
    surf = parse_surface_stream(stream_tokens.cpu().numpy())
    has_obs = surf["has_obs"]
    has_it = surf["has_it"]
    primary_h = surf["primary_h"]
    clause_hs = surf["clause_hs"]
    reset_cpu = reset_mask.detach().cpu().numpy()

    # K_cab = 8 physical drawers per stream
    # State per stream b: drawer_handles[b][d] = surface handle id (-1 if empty)
    drawer_handle = np.full((b, k_cab), -1, dtype=np.int64)
    drawer_last_used = np.full((b, k_cab), -1, dtype=np.int64)
    obs_buf: list[list[list[int]]] = [[[] for _ in range(k_cab)] for _ in range(b)]
    m_slots = torch.zeros(b, k_cab, k_stages, device=dev, dtype=dtype)
    hinv_slots = (eye_k / max(gamma, 1e-4)).view(1, 1, k_stages, k_stages).expand(b, k_cab, k_stages, k_stages).clone()
    lambda_trace = np.zeros((b, k_cab), dtype=np.float64)  # Tr(Lambda_d) for precision-trace eviction
    cusum_stat = np.zeros((b, k_cab), dtype=np.float64)
    w_assoc = np.zeros((b, k_cab, k_cab), dtype=np.float64)

    # Pronoun online-EM accumulators (per stream, reset when an <IT> span begins)
    it_loglik = np.zeros((b, k_cab), dtype=np.float64)
    in_it_prev = np.zeros((b,), dtype=bool)
    last_explicit_drawer = np.zeros((b,), dtype=np.int64)
    active_drawer = np.zeros((b,), dtype=np.int64)

    # Audit telemetry
    cusum_reset_events = np.zeros((b, t_len), dtype=bool)
    phantom_birth_events = np.zeros((b, t_len), dtype=bool)
    evict_events = np.zeros((b, t_len), dtype=bool)
    chosen_handle_trace = np.full((b, t_len), -1, dtype=np.int64)

    v_hat_seq = torch.zeros(b, t_len, D_STATE, device=dev, dtype=dtype)
    logits_multop = torch.zeros(b, t_len, N_STATES, device=dev, dtype=dtype)
    dir_var = torch.zeros(b, t_len, device=dev, dtype=dtype)

    v0_prev_step = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    al_prev_step = torch.zeros(b, k_stages, device=dev, dtype=dtype)
    v_pred_prev = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    jac_prev = torch.zeros(b, D_STATE, k_stages, device=dev, dtype=dtype)
    hinv_prev = (eye_k / max(gamma, 1e-4)).unsqueeze(0).expand(b, k_stages, k_stages).clone()
    v0_obs_store = torch.zeros(b, t_len, D_STATE, device=dev, dtype=dtype)

    def _assign_drawer(bi: int, hid: int, step_t: int) -> int:
        # Check if handle already occupies a drawer
        for d in range(k_cab):
            if drawer_handle[bi, d] == hid:
                drawer_last_used[bi, d] = step_t
                return d
        # Find empty drawer
        for d in range(k_cab):
            if drawer_handle[bi, d] < 0:
                drawer_handle[bi, d] = hid
                drawer_last_used[bi, d] = step_t
                obs_buf[bi][d] = []
                m_slots[bi, d].zero_()
                hinv_slots[bi, d] = eye_k / max(gamma, 1e-4)
                lambda_trace[bi, d] = 0.0
                cusum_stat[bi, d] = 0.0
                return d
        # 12-in-8 overflow: precision-trace eviction argmin Tr(Lambda_d)
        ev_d = int(np.argmin(lambda_trace[bi]))
        evict_events[bi, step_t] = True
        drawer_handle[bi, ev_d] = hid
        drawer_last_used[bi, ev_d] = step_t
        obs_buf[bi][ev_d] = []
        m_slots[bi, ev_d].zero_()
        hinv_slots[bi, ev_d] = eye_k / max(gamma, 1e-4)
        lambda_trace[bi, ev_d] = 0.0
        cusum_stat[bi, ev_d] = 0.0
        w_assoc[bi, ev_d, :] = 0.0
        w_assoc[bi, :, ev_d] = 0.0
        return ev_d

    for t in range(t_len):
        # 1. Absorb transition t-1 -> t if continuous and observed
        if t > 0:
            cont_idx = [bi for bi in range(b) if (not reset_cpu[bi, t]) and has_obs[bi, t]]
            if cont_idx:
                ci_t = torch.tensor(cont_idx, device=dev, dtype=torch.long)
                err_c = v_seq[ci_t, t] - v_pred_prev[ci_t]  # [Nc, 32]
                e8 = err_c @ p_out.T  # [Nc, 8]
                j8 = torch.einsum("sd,bdk->bsk", p_out, jac_prev[ci_t])  # [Nc, 8, K]
                s_mat = sig2_8 * (
                    eye_8.unsqueeze(0) + torch.einsum("bsk,bkl,btl->bst", j8, hinv_prev[ci_t], j8)
                )
                sol8 = torch.linalg.solve(s_mat, e8.unsqueeze(-1)).squeeze(-1)
                maha_vals = (e8 * sol8).sum(dim=-1).clamp_min(0.0).cpu().numpy()
            else:
                maha_vals = np.zeros((0,), dtype=np.float64)

            updated_pairs: list[tuple[int, int]] = []
            for idx_pos, bi in enumerate(cont_idx):
                s_maha = float(maha_vals[idx_pos])
                d_prev = int(active_drawer[bi])

                # Online-EM pronoun likelihood scoring if previous step was <IT>
                if has_it[bi, t - 1] and use_online_em:
                    # Score all occupied drawers causally
                    occ = [d for d in range(k_cab) if drawer_handle[bi, d] >= 0]
                    if occ:
                        occ_t = torch.tensor(occ, device=dev, dtype=torch.long)
                        v_cand, j_cand = model.apply_stages_and_jacobian(
                            v0_prev_step[bi : bi + 1].expand(len(occ), -1),
                            al_prev_step[bi : bi + 1].expand(len(occ), -1),
                            m_slots[bi, occ_t],
                            q_stages,
                        )
                        e_cand = (v_seq[bi : bi + 1, t] - v_cand) @ p_out.T
                        jc8 = torch.einsum("sd,odk->osk", p_out, j_cand)
                        sc = sig2_8 * (eye_8.unsqueeze(0) + torch.einsum("osk,okl,otl->ost", jc8, hinv_slots[bi, occ_t], jc8))
                        solc = torch.linalg.solve(sc, e_cand.unsqueeze(-1)).squeeze(-1)
                        mh = (e_cand * solc).sum(dim=-1).cpu().numpy()
                        for oi, d_occ in enumerate(occ):
                            it_loglik[bi, d_occ] -= 0.5 * float(mh[oi])
                        d_prev = occ[int(np.argmax([it_loglik[bi, d_occ] for d_occ in occ]))]

                # Q_out CUSUM drift reset check
                did_reset = False
                if use_cusum:
                    cusum_stat[bi, d_prev] = max(0.0, cusum_stat[bi, d_prev] + s_maha - cusum_k)
                    if cusum_stat[bi, d_prev] > cusum_h:
                        cusum_stat[bi, d_prev] = 0.0
                        obs_buf[bi][d_prev] = []
                        m_slots[bi, d_prev].zero_()
                        hinv_slots[bi, d_prev] = eye_k / max(gamma, 1e-4)
                        lambda_trace[bi, d_prev] = 0.0
                        cusum_reset_events[bi, t] = True
                        did_reset = True

                # HardChi2 salience gate (skip extreme blip or filler unless CUSUM just reset)
                accept = True
                if use_hard_chi2 and (not did_reset) and (s_maha > chi2_hi):
                    accept = False
                if accept:
                    obs_buf[bi][d_prev].append(t - 1)
                    updated_pairs.append((bi, d_prev))

            if updated_pairs:
                n_up = len(updated_pairs)
                max_obs = max(len(obs_buf[bi][d]) for bi, d in updated_pairs)
                v0_u = torch.zeros(n_up, max_obs, D_STATE, device=dev, dtype=dtype)
                al_u = torch.zeros(n_up, max_obs, k_stages, device=dev, dtype=dtype)
                vt_u = torch.zeros(n_up, max_obs, D_STATE, device=dev, dtype=dtype)
                vm_u = torch.zeros(n_up, max_obs, device=dev, dtype=torch.bool)
                ri, cj, bg, sg = [], [], [], []
                for ui, (bi, d) in enumerate(updated_pairs):
                    for ci, st_i in enumerate(obs_buf[bi][d]):
                        ri.append(ui)
                        cj.append(ci)
                        bg.append(bi)
                        sg.append(st_i)
                ri_t = torch.tensor(ri, device=dev, dtype=torch.long)
                cj_t = torch.tensor(cj, device=dev, dtype=torch.long)
                bg_t = torch.tensor(bg, device=dev, dtype=torch.long)
                sg_t = torch.tensor(sg, device=dev, dtype=torch.long)
                v0_u[ri_t, cj_t] = v0_obs_store[bg_t, sg_t]
                al_u[ri_t, cj_t] = alpha_seq[bg_t, sg_t]
                vt_u[ri_t, cj_t] = v_seq[bg_t, sg_t + 1]
                vm_u[ri_t, cj_t] = True

                m_sol, hinv_sol, _ = model.gn_rls_solve(
                    v0_u, al_u, vt_u, vm_u, q_stages,
                    gamma=gamma, damping=damping, n_iters=n_iters, n_starts=n_starts,
                )
                up_b = torch.tensor([bi for bi, _ in updated_pairs], device=dev, dtype=torch.long)
                up_d = torch.tensor([d for _, d in updated_pairs], device=dev, dtype=torch.long)
                m_slots[up_b, up_d] = m_sol
                hinv_slots[up_b, up_d] = hinv_sol
                # Precision trace Tr(Lambda) approx sum(1 / eig(H_inv)) = Tr(H_inv^{-1}) ~ k^2 / Tr(H_inv)
                tr_hinv = torch.diagonal(hinv_sol, dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-6)
                tr_lam = (float(k_stages * k_stages) / tr_hinv).cpu().numpy()
                for ui, (bi, d) in enumerate(updated_pairs):
                    lambda_trace[bi, d] = float(tr_lam[ui])

        # 2. Route step t to drawer & log co-occurrences
        for bi in range(b):
            if has_it[bi, t]:
                if not in_it_prev[bi]:
                    it_loglik[bi].fill(0.0)
                in_it_prev[bi] = True
                if use_online_em:
                    occ = [d for d in range(k_cab) if drawer_handle[bi, d] >= 0]
                    if (t > 0) and (not reset_cpu[bi, t]) and occ and has_it[bi, t - 1]:
                        d_sel = occ[int(np.argmax([it_loglik[bi, d_occ] for d_occ in occ]))]
                    else:
                        d_sel = int(last_explicit_drawer[bi])
                else:
                    d_sel = int(last_explicit_drawer[bi])
                active_drawer[bi] = d_sel
                chosen_handle_trace[bi, t] = drawer_handle[bi, d_sel]
            else:
                in_it_prev[bi] = False
                hs = clause_hs[bi][t]
                ds = [_assign_drawer(bi, h, t) for h in hs]
                if len(ds) >= 2:
                    for i in range(len(ds)):
                        for j in range(i + 1, len(ds)):
                            d1, d2 = ds[i], ds[j]
                            w_assoc[bi, d1, d2] += 1.0
                            w_assoc[bi, d2, d1] += 1.0
                prim_h = int(primary_h[bi, t])
                if prim_h >= 0:
                    d_sel = _assign_drawer(bi, prim_h, t)
                else:
                    d_sel = int(last_explicit_drawer[bi])
                active_drawer[bi] = d_sel
                last_explicit_drawer[bi] = d_sel
                chosen_handle_trace[bi, t] = drawer_handle[bi, d_sel]

        # 3. Compute causal prediction for step t (chaining v_hat for unlabelled PyTrace steps)
        act_t = torch.tensor(active_drawer, device=dev, dtype=torch.long)
        b_idx = torch.arange(b, device=dev)
        m_cur = m_slots[b_idx, act_t].clone()
        hinv_cur = hinv_slots[b_idx, act_t]

        if use_w_assoc and gamma_recon > 0.0:
            w_t = torch.tensor(w_assoc, device=dev, dtype=dtype)[b_idx, act_t]  # [B, k_cab]
            w_sum = w_t.sum(dim=-1, keepdim=True).clamp_min(1.0)
            w_norm = w_t / w_sum
            m_ctx = m_slots * p_ctx.view(1, 1, k_stages)
            m_cur = m_cur + float(gamma_recon) * torch.einsum("bd,bdk->bk", w_norm, m_ctx)

        # Neutral m=0 on very first step of <IT> under Online-EM
        if use_online_em:
            first_it = torch.tensor(
                [bool(has_it[bi, t] and (t == 0 or not has_it[bi, t - 1])) for bi in range(b)],
                device=dev, dtype=torch.bool,
            )
            m_cur = torch.where(first_it.unsqueeze(-1), torch.zeros_like(m_cur), m_cur)

        obs_t = torch.tensor(has_obs[:, t], device=dev, dtype=torch.bool)
        if t == 0:
            v_in_t = v_seq[:, 0]
        else:
            rst_t = reset_mask[:, t]
            use_obs_t = obs_t | rst_t
            v_in_t = torch.where(use_obs_t.unsqueeze(-1), v_seq[:, t], v_hat_seq[:, t - 1])

        v0_t = torch.bmm(a0_seq[:, t], v_in_t.unsqueeze(-1)).squeeze(-1)
        v0_obs_store[:, t] = v0_t
        v_hat_t, jac_t = model.apply_stages_and_jacobian(v0_t, alpha_seq[:, t], m_cur, q_stages)

        v_hat_seq[:, t] = v_hat_t
        logits_multop[:, t] = model.readout(v_hat_t)
        dir_var[:, t] = torch.einsum("bdk,bkl,bdl->b", jac_t, hinv_cur, jac_t).clamp_min(0.0) / float(D_STATE)

        v0_prev_step = v0_t
        al_prev_step = alpha_seq[:, t]
        v_pred_prev = v_hat_t
        jac_prev = jac_t
        hinv_prev = hinv_cur

    logits_raw = model.forward_kv_head(v_hat_seq, reset_mask, logits_multop) if use_kv_head else logits_multop
    logits_cal = bayescal_dir_logits(logits_raw.cpu().numpy(), t_val=t_val, kappa=kappa, dir_var=dir_var.cpu().numpy())

    return {
        "logits": logits_cal,
        "logits_raw": logits_raw.cpu().numpy(),
        "dir_var": dir_var.cpu().numpy(),
        "cusum_reset_events": cusum_reset_events,
        "phantom_birth_events": phantom_birth_events,
        "evict_events": evict_events,
        "chosen_handle_trace": chosen_handle_trace,
        "drawer_handle_final": drawer_handle,
    }


def extract_stress_xray(
    s1_split: Any,
    s1_out: dict[str, Any],
    s2_split: Any,
    s2_logits: np.ndarray,
    s2_swap_logits: np.ndarray | None,
    s3_split: Any,
    s3_logits: np.ndarray,
    s4_split: Any,
    s4_logits: np.ndarray,
    grad_survival_ratio: float,
) -> dict[str, Any]:
    """Compute the full 11-metric X-Ray vector + ECE from post-hoc split metadata."""
    # S1 audits
    m1 = s1_split.meta
    resets = s1_out.get("cusum_reset_events")
    births = s1_out.get("phantom_birth_events")
    chosen = s1_out.get("chosen_handle_trace")
    d_final = s1_out.get("drawer_handle_final")
    n1 = s1_split.targets.shape[0]

    blip_false_reset = 0.0
    true_flip_reset = 0.0
    phantom_clone_rate = 0.0
    pronoun_misroute = 0.0
    retention_12_in_8 = 0.0

    if resets is not None:
        bf, tf, pb = [], [], []
        for bi in range(n1):
            tb = int(m1["t_blip"][bi])
            tfp = int(m1["t_flip"][bi])
            bf.append(float(resets[bi, max(0, tb) : min(tb + 2, resets.shape[1])].any()))
            tf.append(float(resets[bi, max(0, tfp) : min(tfp + 6, resets.shape[1])].any()))
            pb.append(float(births[bi, max(0, tfp) : min(tfp + 6, births.shape[1])].any()) if births is not None else 0.0)
        blip_false_reset = float(np.mean(bf))
        true_flip_reset = float(np.mean(tf))
        phantom_clone_rate = float(np.mean(pb))

    if chosen is not None and d_final is not None:
        # Compare chosen handle during <IT> vs handle assigned to referent e_0 earlier
        mis_list, ret_list = [], []
        for bi in range(n1):
            it_steps = np.where(m1["is_it_step"][bi])[0]
            # Primary handle assigned to ent_gt==0 before t_flip
            e0_steps = np.where((m1["ent_gt"][bi] == 0) & (~m1["is_it_step"][bi]))[0]
            if len(it_steps) > 0 and len(e0_steps) > 0:
                ref_h = int(chosen[bi, e0_steps[0]])
                # Ignore very first <IT> step where neutral prior is used
                eval_it = it_steps[1:] if len(it_steps) > 1 else it_steps
                mis_list.append(float((chosen[bi, eval_it] != ref_h).mean()))
            # Recurring entities retained in 8 drawers at stream end
            rec_handles = set()
            for eid in m1["recurring_ent_ids"][bi]:
                es = np.where((m1["ent_gt"][bi] == eid) & (~m1["is_it_step"][bi]))[0]
                if len(es) > 0:
                    rec_handles.add(int(chosen[bi, es[0]]))
            kept = sum(1 for h in rec_handles if h in set(int(x) for x in d_final[bi] if x >= 0))
            ret_list.append(float(kept / max(len(rec_handles), 1)))
        pronoun_misroute = float(np.mean(mis_list)) if mis_list else 0.0
        retention_12_in_8 = float(np.mean(ret_list)) if ret_list else 0.0

    # S2 audits: Abelian swap err + Irreversible vs Reversible acc gap
    m2 = s2_split.meta
    law = m2["law_gt"]
    rev_mask = s2_split.eval_mask & ((law == 0) | (law == 1))[:, None]
    irrev_mask = s2_split.eval_mask & (law == 2)[:, None]
    rev_acc = nll_acc_from_logits(s2_logits, s2_split.targets, mask=rev_mask)["acc"]
    irrev_acc = nll_acc_from_logits(s2_logits, s2_split.targets, mask=irrev_mask)["acc"]

    abelian_swap_err = 0.0
    if s2_swap_logits is not None:
        ab_idx = np.where(law == 0)[0]
        errs = []
        for bi in ab_idx:
            t_end = int(m2["stream_lengths"][bi]) - 1
            p1 = np.exp(s2_logits[bi, t_end] - s2_logits[bi, t_end].max())
            p1 /= p1.sum()
            p2 = np.exp(s2_swap_logits[bi, t_end] - s2_swap_logits[bi, t_end].max())
            p2 /= p2.sum()
            errs.append(float(0.5 * np.abs(p1 - p2).sum()))
        abelian_swap_err = float(np.mean(errs)) if errs else 0.0

    # S3 audits: hop1..hop8 core curve & bleed
    m3 = s3_split.meta
    hop_curve = [
        nll_acc_from_logits(s3_logits, s3_split.targets, mask=m3["hop_mask"][:, h_i, :])["acc"]
        for h_i in range(8)
    ]
    hop8_bleed = float(hop_curve[0] - hop_curve[7])

    # ECE (overall, epistemic on det S2+S3+S4, aleatoric on stochastic S1 steps)
    l_s1 = s1_out["logits"]
    stoch_m = s1_split.eval_mask & m1["is_stochastic"]
    det_logits = np.concatenate([
        s2_logits[s2_split.eval_mask],
        s3_logits[s3_split.eval_mask],
        s4_logits[s4_split.eval_mask],
    ], axis=0)
    det_tgts = np.concatenate([
        s2_split.targets[s2_split.eval_mask],
        s3_split.targets[s3_split.eval_mask],
        s4_split.targets[s4_split.eval_mask],
    ], axis=0)
    all_logits = np.concatenate([l_s1[s1_split.eval_mask], det_logits], axis=0)
    all_tgts = np.concatenate([s1_split.targets[s1_split.eval_mask], det_tgts], axis=0)

    return {
        "blip_false_reset_rate": blip_false_reset,
        "true_flip_reset_rate": true_flip_reset,
        "flip_phantom_clone_birth_rate": phantom_clone_rate,
        "pronoun_misroute_under_flip_rate": pronoun_misroute,
        "recurring_entity_retention_12_in_8": retention_12_in_8,
        "abelian_swap_err": abelian_swap_err,
        "irreversible_fsm_acc": irrev_acc,
        "irreversible_vs_reversible_acc_gap": float(rev_acc - irrev_acc),
        "hop1_to_hop8_core_curve": hop_curve,
        "hop8_core_bleed": hop8_bleed,
        "pytrace_grad_survival_ratio": float(grad_survival_ratio),
        "ece_calibration": {
            "overall": compute_ece_15(all_logits, all_tgts),
            "epistemic": compute_ece_15(det_logits, det_tgts),
            "aleatoric": compute_ece_15(l_s1, s1_split.targets, mask=stoch_m),
        },
    }
