"""Task B1: Honest ProPara R2 Next-State Grounding on Frozen Qwen3-0.6B H_mid."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from imm_stage10b_wall2_qwen_text.models import (
    CausalHeadB1,
    GatedDeltaNetB1,
    IMMv2ProParaModel,
    solve_gn_rls_b1,
)
from imm_stage10b_wall2_qwen_text.propara_loader import (
    N_STATE,
    STATE_ABSENT,
    group_propara_trajectories,
    score_propara_logits,
)
from imm_stage10b_wall2_qwen_text.stats_utils import (
    HMID_CACHE_DIR,
    auroc_score,
    count_trainable_params,
    fit_temperature_on_val,
    nll_acc_from_logits,
    seed_everything,
)


def _trajs_to_padded_tensors(
    split_data: dict[str, Any],
    device: torch.device,
) -> tuple[list[dict[str, Any]], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ProPara trajectories into padded [N_traj, T_max, 1024] tensors (zero oracle fields)."""
    rows_meta = [
        {
            "para_id": split_data["para_ids"][i],
            "entity": split_data["participant_names"][i],
            "step": int(split_data["steps"][i]),
        }
        for i in range(len(split_data["para_ids"]))
    ]
    trajs = group_propara_trajectories(rows_meta)
    n_tr = len(trajs)
    t_max = max(tr["length"] for tr in trajs)
    h_all = split_data["h_mid"]
    ny_all = split_data["next_state"]

    h_pad = torch.zeros(n_tr, t_max, h_all.shape[1], dtype=torch.float32, device=device)
    ny_pad = torch.full((n_tr, t_max), -100, dtype=torch.long, device=device)
    mask = torch.zeros(n_tr, t_max, dtype=torch.bool, device=device)

    for i, tr in enumerate(trajs):
        idx = torch.tensor(tr["orig_indices"], dtype=torch.long)
        t = tr["length"]
        h_pad[i, :t] = h_all[idx].to(device=device, dtype=torch.float32)
        ny_pad[i, :t] = ny_all[idx].to(device=device)
        mask[i, :t] = True
    return trajs, h_pad, ny_pad, mask


def _vicreg_infonce_loss(e_raw: torch.Tensor, labels: torch.Tensor, temp: float = 0.25) -> torch.Tensor:
    """VICReg variance floor (std >= 1.0) + off-diag covariance decorrelation + InfoNCE alignment."""
    # e_raw: [M, D], labels: [M]
    if e_raw.shape[0] < 4:
        return torch.zeros((), device=e_raw.device, dtype=e_raw.dtype)
    std = torch.sqrt(e_raw.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()

    centered = e_raw - e_raw.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / float(max(e_raw.shape[0] - 1, 1))
    diag = torch.diag(torch.diag(cov))
    off_diag = cov - diag
    cov_loss = (off_diag ** 2).sum() / float(e_raw.shape[1])

    # Supervised InfoNCE transition-state alignment on train rows only
    z = F.normalize(e_raw, p=2, dim=-1)
    sim = (z @ z.T) / float(temp)
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    same = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    valid_anchor = same.any(dim=1)
    if valid_anchor.any():
        sim_masked = sim.masked_fill(eye, -1e9)
        log_prob = sim_masked - torch.logsumexp(sim_masked, dim=1, keepdim=True)
        pos_cnt = same.float().sum(dim=1).clamp_min(1.0)
        nce = -(log_prob * same.float()).sum(dim=1) / pos_cnt
        nce_loss = nce[valid_anchor].mean()
    else:
        nce_loss = torch.zeros((), device=e_raw.device, dtype=e_raw.dtype)

    return 2.0 * var_loss + 0.5 * cov_loss + 0.5 * nce_loss


@torch.no_grad()
def _infer_seq_logits(
    model: nn.Module,
    trajs: list[dict[str, Any]],
    h_pad: torch.Tensor,
    n_rows: int,
) -> np.ndarray:
    model.eval()
    logits_seq = model(h_pad).detach().cpu().numpy().astype(np.float64)
    out = np.zeros((n_rows, N_STATE), dtype=np.float64)
    for i, tr in enumerate(trajs):
        for t, orig_idx in enumerate(tr["orig_indices"]):
            out[orig_idx] = logits_seq[i, t]
    return out


def _train_seq_b1(
    name: str,
    model: nn.Module,
    tr_h: torch.Tensor,
    tr_ny: torch.Tensor,
    dev_h: torch.Tensor,
    dev_ny: torch.Tensor,
    dev_mask: torch.Tensor,
    gates: dict[str, Any],
    seed: int,
    seed_off: int,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    seed_everything(int(seed) * 100 + int(seed_off))
    model = model.to(device)
    pinfo = count_trainable_params(model)
    assert int(gates["b1_param_lo"]) <= pinfo["trainable"] <= int(gates["b1_param_hi"]), (
        f"{name} trainable={pinfo['trainable']} outside [{gates['b1_param_lo']}, {gates['b1_param_hi']}]"
    )

    epochs = int(gates["b1_epochs"])
    bs = int(gates["b1_batch_trajs"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["b1_lr"]), weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["b1_lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 100 + int(seed_off))

    best_nll = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    n_tr = tr_h.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=gen).to(device)
        for s0 in range(0, n_tr, bs):
            idx = perm[s0 : s0 + bs]
            logits = model(tr_h[idx])
            loss = F.cross_entropy(logits.reshape(-1, N_STATE), tr_ny[idx].reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            dl = model(dev_h)
            dnll = float(F.cross_entropy(dl[dev_mask], dev_ny[dev_mask]).item())
            if dnll < best_nll:
                best_nll = dnll
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, {
        "params": pinfo,
        "wall_clock_s": float(time.perf_counter() - t0),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "best_dev_nll": float(best_nll),
    }


def _train_immv2_b1(
    tr_h: torch.Tensor,
    tr_ny: torch.Tensor,
    tr_mask: torch.Tensor,
    dev_h: torch.Tensor,
    dev_ny: torch.Tensor,
    dev_mask: torch.Tensor,
    gates: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[IMMv2ProParaModel, dict[str, Any]]:
    seed_everything(int(seed) * 100 + 23)
    model = IMMv2ProParaModel(
        d_in=int(gates["qwen_hidden_size"]),
        d_model=int(gates["b1_d_model"]),
        d_m=int(gates["b1_d_m"]),
        n_classes=N_STATE,
    ).to(device)
    pinfo = count_trainable_params(model)
    assert int(gates["b1_param_lo"]) <= pinfo["trainable"] <= int(gates["b1_param_hi"]), (
        f"IMMv2 trainable={pinfo['trainable']} outside [{gates['b1_param_lo']}, {gates['b1_param_hi']}]"
    )

    epochs = int(gates["b1_epochs"])
    bs = int(gates["b1_batch_trajs"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["b1_lr"]), weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["b1_lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 100 + 23)

    best_nll = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    n_tr = tr_h.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=gen).to(device)
        for s0 in range(0, n_tr, bs):
            idx = perm[s0 : s0 + bs]
            hb = tr_h[idx]
            nyb = tr_ny[idx]
            mkb = tr_mask[idx]

            # 1. VICReg + InfoNCE loss on raw E_obs (stop-sign protects it from downstream collapse)
            e_raw = model.encode_e_obs_raw(hb[mkb])
            loss_obs = _vicreg_infonce_loss(e_raw, nyb[mkb])

            # 2. Causal MultOp + prefix GN-RLS on detached e_obs
            v0, g, y_obs = model.extract_base_trajectory(hb)
            Q = model.cayley_stages()
            t_len = hb.shape[1]
            t_pre = max(1, t_len // 2)
            # Only fit prefix RLS on valid prefix steps; mask padded prefix slots via zero g
            g_pre = g[:, :t_pre] * mkb[:, :t_pre].unsqueeze(-1).float()
            m_star, _, _ = solve_gn_rls_b1(model, v0[:, :t_pre], g_pre, y_obs[:, :t_pre], Q, gamma=1.0, n_steps=2)
            m_exp = m_star.unsqueeze(1).expand(-1, t_len, -1)
            v_hat, _ = model.compose_and_jacobian(v0, g, m_exp, Q, need_jac=False)
            logits = model.readout(v_hat)

            loss_ce = F.cross_entropy(logits[mkb], nyb[mkb])
            loss_align = F.mse_loss(y_obs[mkb], v_hat[mkb].detach())
            loss_reg = 0.002 * (m_star ** 2).mean()
            loss = loss_ce + 0.5 * loss_obs + 0.25 * loss_align + loss_reg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v0_d, g_d, _ = model.extract_base_trajectory(dev_h)
            dl = model.readout(v0_d)
            dnll = float(F.cross_entropy(dl[dev_mask], dev_ny[dev_mask]).item())
            if dnll < best_nll:
                best_nll = dnll
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, {
        "params": pinfo,
        "wall_clock_s": float(time.perf_counter() - t0),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "best_dev_nll": float(best_nll),
    }


@torch.no_grad()
def _run_immv2_rls_inference(
    model: IMMv2ProParaModel,
    trajs: list[dict[str, Any]],
    h_pad: torch.Tensor,
    n_rows: int,
    *,
    persistent: bool,
    gamma: float,
    chi2_thresh: float = 12.0,
    mdl_lam: float = 0.0,
    cur_states_ext: np.ndarray | None = None,
    precomputed: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Causal step-by-step RLS inference (Episodic or HardChi2-gated Persistent). Zero oracle keys."""
    model.eval()
    if precomputed is None:
        v0_all, g_all, y_obs_all = model.extract_base_trajectory(h_pad)
        Q = model.cayley_stages()
    else:
        v0_all, g_all, y_obs_all, Q = precomputed
    w_ro = model.readout.weight.detach()  # [3, 64]
    q_out, _ = torch.linalg.qr(w_ro.T)    # [64, 3]
    eye_k = torch.eye(model.d_m, device=h_pad.device, dtype=torch.float32)

    logits_out = np.zeros((n_rows, N_STATE), dtype=np.float64)
    dir_var_out = np.zeros((n_rows, N_STATE), dtype=np.float64)

    # Fast batched pass for all trajectories first (exact for Episodic & 1-para Persistent entities)
    n_tr, t_max, _ = v0_all.shape
    m_cur_b = torch.zeros(n_tr, model.d_m, device=h_pad.device)
    jtj_cur_b = torch.zeros(n_tr, model.d_m, model.d_m, device=h_pad.device)
    logits_seq = torch.zeros(n_tr, t_max, N_STATE, device=h_pad.device)
    dv_seq = torch.zeros(n_tr, t_max, N_STATE, device=h_pad.device)
    for t in range(t_max):
        if t > 0:
            m_cur_b, jtj_cur_b, _ = solve_gn_rls_b1(
                model, v0_all[:, :t], g_all[:, :t], y_obs_all[:, :t], Q, gamma=float(gamma), n_steps=1, init_m=m_cur_b
            )
        v_hat, jac_t = model.compose_and_jacobian(v0_all[:, t], g_all[:, t], m_cur_b, Q, need_jac=True)
        assert jac_t is not None
        logits_seq[:, t] = model.readout(v_hat)
        cov_m = torch.linalg.inv(jtj_cur_b + float(gamma) * eye_k.unsqueeze(0))
        wb = torch.einsum("cd,bdk->bck", w_ro, jac_t)
        dv_seq[:, t] = torch.sum((wb @ cov_m) * wb, dim=-1)
    lg_np = logits_seq.cpu().numpy().astype(np.float64)
    dv_np = dv_seq.cpu().numpy().astype(np.float64)
    for i, tr in enumerate(trajs):
        for t, orig_idx in enumerate(tr["orig_indices"]):
            logits_out[orig_idx] = lg_np[i, t]
            dir_var_out[orig_idx] = dv_np[i, t]

    if not persistent:
        return {"logits": logits_out, "dir_var": dir_var_out, "mdl_auroc": 0.5}

    # For Persistent, only participants appearing in >= 2 paragraphs differ from Episodic
    ent_counts: dict[str, int] = defaultdict(int)
    for tr in trajs:
        ent_counts[tr["participant"]] += 1

    persist: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    mdl_scores: list[float] = []
    mdl_labels: list[int] = []

    for i, tr in enumerate(trajs):
        ent = tr["participant"]
        if ent_counts[ent] < 2:
            continue
        t_len = tr["length"]
        v0_i = v0_all[i : i + 1, :t_len]
        g_i = g_all[i : i + 1, :t_len]
        y_i = y_obs_all[i : i + 1, :t_len]

        use_prior = False
        if ent in persist:
            jtj_p, u_p, m_p = persist[ent]
            v_pred0, jac0 = model.compose_and_jacobian(
                v0_i[:, 0], g_i[:, 0], m_p.unsqueeze(0), Q, need_jac=True
            )
            assert jac0 is not None
            err_q = ((y_i[:, 0] - v_pred0) @ q_out).squeeze(0)
            cov_p = torch.linalg.inv(jtj_p + float(gamma) * eye_k)
            jac_q = q_out.T @ jac0.squeeze(0)
            s_q = 0.5 * torch.eye(N_STATE, device=h_pad.device) + jac_q @ cov_p @ jac_q.T
            chi2_birth = float((err_q @ torch.linalg.solve(s_q, err_q)).item())

            s_obs0 = int(model.readout(y_i[:, 0]).argmax(dim=-1).item())
            lp_null = F.log_softmax(model.readout(v0_i[:, 0]), dim=-1)[0, s_obs0].item()
            lp_pers = F.log_softmax(model.readout(v_pred0), dim=-1)[0, s_obs0].item()
            delta_mdl = float(lp_pers - lp_null)

            mdl_scores.append(delta_mdl)
            if cur_states_ext is not None:
                c_s = int(cur_states_ext[tr["orig_indices"][0]])
                mdl_labels.append(0 if c_s == STATE_ABSENT else 1)

            if chi2_birth <= float(chi2_thresh) and delta_mdl > float(mdl_lam):
                use_prior = True

        if use_prior:
            jtj_prior, u_prior, m_prior = persist[ent]
            jtj_cur = jtj_prior.unsqueeze(0)
            u_cur = u_prior.unsqueeze(0)
            m_cur = m_prior.unsqueeze(0)
        else:
            jtj_cur = torch.zeros(1, model.d_m, model.d_m, device=h_pad.device)
            u_cur = torch.zeros(1, model.d_m, device=h_pad.device)
            m_cur = torch.zeros(1, model.d_m, device=h_pad.device)

        para_mdls: list[float] = []
        for t, orig_idx in enumerate(tr["orig_indices"]):
            if t > 0:
                m_cur, jtj_upd, u_upd = solve_gn_rls_b1(
                    model,
                    v0_i[:, :t],
                    g_i[:, :t],
                    y_i[:, :t],
                    Q,
                    gamma=float(gamma),
                    n_steps=1,
                    init_m=m_cur,
                    init_jtj=jtj_prior.unsqueeze(0) if use_prior else None,
                    init_u=u_prior.unsqueeze(0) if use_prior else None,
                )
                jtj_cur, u_cur = jtj_upd, u_upd
                s_obs_t = int(model.readout(y_i[:, t]).argmax(dim=-1).item())
                lp_null = F.log_softmax(model.readout(v0_i[:, t]), dim=-1)[0, s_obs_t].item()
                v_tmp, _ = model.compose_and_jacobian(v0_i[:, t], g_i[:, t], m_cur, Q, need_jac=False)
                lp_rls = F.log_softmax(model.readout(v_tmp), dim=-1)[0, s_obs_t].item()
                dm = float(lp_rls - lp_null)
                para_mdls.append(dm)
                mdl_scores.append(dm)
                if cur_states_ext is not None:
                    c_s = int(cur_states_ext[orig_idx])
                    mdl_labels.append(0 if c_s == STATE_ABSENT else 1)

            v_hat, jac_t = model.compose_and_jacobian(v0_i[:, t], g_i[:, t], m_cur, Q, need_jac=True)
            assert jac_t is not None
            lg = model.readout(v_hat)[0].cpu().numpy().astype(np.float64)
            logits_out[orig_idx] = lg

            cov_m = torch.linalg.inv(jtj_cur[0] + float(gamma) * eye_k)
            wb = w_ro @ jac_t[0]
            dv = torch.sum((wb @ cov_m) * wb, dim=-1).cpu().numpy().astype(np.float64)
            dir_var_out[orig_idx] = dv

        if not para_mdls or float(np.mean(para_mdls)) > float(mdl_lam):
            persist[ent] = (jtj_cur[0].clone(), u_cur[0].clone(), m_cur[0].clone())

    mdl_auroc = (
        auroc_score(np.asarray(mdl_scores), np.asarray(mdl_labels))
        if (mdl_scores and mdl_labels)
        else 0.5
    )
    return {
        "logits": logits_out,
        "dir_var": dir_var_out,
        "mdl_auroc": float(mdl_auroc),
    }


def _apply_centered_bayescal_dir(
    logits: np.ndarray,
    dir_var: np.ndarray,
    kappa: float,
    temp: float,
) -> np.ndarray:
    """Centered BayesCal-Dir: center logits before directional variance & T* scaling."""
    centered = logits - np.mean(logits, axis=-1, keepdims=True)
    denom = np.sqrt(1.0 + float(kappa) * np.maximum(dir_var, 0.0))
    return (centered / denom) / float(temp)


def _tune_centered_bayescal_on_val(
    dev_logits: np.ndarray,
    dev_dir_var: np.ndarray,
    dev_targets: np.ndarray,
    kappa_grid: list[float],
) -> tuple[float, float]:
    best_nll = float("inf")
    best = (1.0, 0.0)
    centered = dev_logits - np.mean(dev_logits, axis=-1, keepdims=True)
    for kappa in kappa_grid:
        denom = np.sqrt(1.0 + float(kappa) * np.maximum(dev_dir_var, 0.0))
        scaled = centered / denom
        t_star = fit_temperature_on_val(scaled, dev_targets, temp_grid=np.geomspace(0.25, 8.0, 41))
        nll, _ = nll_acc_from_logits(scaled / t_star, dev_targets)
        if nll < best_nll:
            best_nll = nll
            best = (float(t_star), float(kappa))
    return best


def run_task_b1(
    seed: int,
    gates: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Run all Task B1 ProPara arms + return artifacts for mechanistic X-Ray."""
    cache = torch.load(HMID_CACHE_DIR / "propara_hmid.pt", map_location="cpu", weights_only=False)
    held_entities = set(cache["meta"]["held_entities"])

    tr_trajs, tr_h, tr_ny, tr_mask = _trajs_to_padded_tensors(cache["train"], device)
    dev_trajs, dev_h, dev_ny, dev_mask = _trajs_to_padded_tensors(cache["dev"], device)
    test_trajs, test_h, test_ny, test_mask = _trajs_to_padded_tensors(cache["test"], device)

    dev_rows = [
        {"para_id": cache["dev"]["para_ids"][i], "entity": cache["dev"]["participant_names"][i], "step": int(cache["dev"]["steps"][i]), "next_state": int(cache["dev"]["next_state"][i])}
        for i in range(len(cache["dev"]["para_ids"]))
    ]
    test_rows = [
        {"para_id": cache["test"]["para_ids"][i], "entity": cache["test"]["participant_names"][i], "step": int(cache["test"]["steps"][i]), "next_state": int(cache["test"]["next_state"][i])}
        for i in range(len(cache["test"]["para_ids"]))
    ]
    dev_targets = cache["dev"]["next_state"].numpy()
    test_cur_states = cache["test"]["cur_state"].numpy()

    arms_out: dict[str, Any] = dict(cache["baselines"])

    # 1. CausalHead & GatedDeltaNet
    for arm_name, cls, off in (
        ("10b-Qwen3-CausalHead", CausalHeadB1, 11),
        ("10b-Qwen3-GatedDeltaNet", GatedDeltaNetB1, 17),
    ):
        mdl = cls(d_in=int(gates["qwen_hidden_size"]), d_model=int(gates["b1_d_model"]), n_classes=N_STATE)
        mdl, fit_meta = _train_seq_b1(
            arm_name, mdl, tr_h, tr_ny, dev_h, dev_ny, dev_mask, gates, seed, off, device
        )
        dev_lg = _infer_seq_logits(mdl, dev_trajs, dev_h, len(dev_rows))
        test_lg = _infer_seq_logits(mdl, test_trajs, test_h, len(test_rows))
        t_star = fit_temperature_on_val(dev_lg, dev_targets)
        arms_out[arm_name] = {
            "params": fit_meta["params"],
            "temp_cal": float(t_star),
            "wall_clock_s": fit_meta["wall_clock_s"],
            "peak_vram_bytes": fit_meta["peak_vram_bytes"],
            "slices": score_propara_logits(test_rows, test_lg, held_entities, temp=t_star),
        }
        del mdl

    # 2. IMMv2 (Episodic & Persistent)
    imm_mdl, imm_meta = _train_immv2_b1(tr_h, tr_ny, tr_mask, dev_h, dev_ny, dev_mask, gates, seed, device)
    imm_mdl.eval()
    with torch.no_grad():
        pre_dev = (*imm_mdl.extract_base_trajectory(dev_h), imm_mdl.cayley_stages())
        pre_test = (*imm_mdl.extract_base_trajectory(test_h), imm_mdl.cayley_stages())

    # Tune gamma on dev for Episodic
    best_g = 1.0
    best_g_nll = float("inf")
    for g_cand in gates["b1_gamma_grid"]:
        d_res = _run_immv2_rls_inference(
            imm_mdl, dev_trajs, dev_h, len(dev_rows), persistent=False, gamma=float(g_cand), precomputed=pre_dev
        )
        t_c, k_c = _tune_centered_bayescal_on_val(d_res["logits"], d_res["dir_var"], dev_targets, gates["b1_kappa_grid"])
        sc = _apply_centered_bayescal_dir(d_res["logits"], d_res["dir_var"], k_c, t_c)
        nll_c, _ = nll_acc_from_logits(sc, dev_targets)
        if nll_c < best_g_nll:
            best_g_nll = nll_c
            best_g = float(g_cand)

    # Episodic evaluation
    d_epi = _run_immv2_rls_inference(imm_mdl, dev_trajs, dev_h, len(dev_rows), persistent=False, gamma=best_g, precomputed=pre_dev)
    t_epi, k_epi = _tune_centered_bayescal_on_val(d_epi["logits"], d_epi["dir_var"], dev_targets, gates["b1_kappa_grid"])
    te_epi = _run_immv2_rls_inference(imm_mdl, test_trajs, test_h, len(test_rows), persistent=False, gamma=best_g, precomputed=pre_test)
    sc_epi = _apply_centered_bayescal_dir(te_epi["logits"], te_epi["dir_var"], k_epi, t_epi)
    arms_out["10b-Qwen3-IMMv2-Episodic"] = {
        "params": imm_meta["params"],
        "gamma": float(best_g),
        "kappa": float(k_epi),
        "temp_cal": float(t_epi),
        "wall_clock_s": imm_meta["wall_clock_s"],
        "peak_vram_bytes": imm_meta["peak_vram_bytes"],
        "slices": score_propara_logits(test_rows, sc_epi, held_entities, temp=1.0),
    }

    # Tune HardChi2 + MDL threshold on dev for Persistent
    best_p_cfg = (12.0, 0.0)
    best_p_nll = float("inf")
    for c2 in gates["b1_chi2_thresh_grid"]:
        for mlam in gates["b1_mdl_lam_grid"]:
            d_p = _run_immv2_rls_inference(
                imm_mdl, dev_trajs, dev_h, len(dev_rows), persistent=True, gamma=best_g, chi2_thresh=float(c2), mdl_lam=float(mlam), precomputed=pre_dev
            )
            t_c, k_c = _tune_centered_bayescal_on_val(d_p["logits"], d_p["dir_var"], dev_targets, gates["b1_kappa_grid"])
            sc = _apply_centered_bayescal_dir(d_p["logits"], d_p["dir_var"], k_c, t_c)
            nll_c, _ = nll_acc_from_logits(sc, dev_targets)
            if nll_c < best_p_nll:
                best_p_nll = nll_c
                best_p_cfg = (float(c2), float(mlam))

    d_per = _run_immv2_rls_inference(
        imm_mdl, dev_trajs, dev_h, len(dev_rows), persistent=True, gamma=best_g, chi2_thresh=best_p_cfg[0], mdl_lam=best_p_cfg[1], precomputed=pre_dev
    )
    t_per, k_per = _tune_centered_bayescal_on_val(d_per["logits"], d_per["dir_var"], dev_targets, gates["b1_kappa_grid"])
    te_per = _run_immv2_rls_inference(
        imm_mdl,
        test_trajs,
        test_h,
        len(test_rows),
        persistent=True,
        gamma=best_g,
        chi2_thresh=best_p_cfg[0],
        mdl_lam=best_p_cfg[1],
        cur_states_ext=test_cur_states,
        precomputed=pre_test,
    )
    sc_per = _apply_centered_bayescal_dir(te_per["logits"], te_per["dir_var"], k_per, t_per)
    arms_out["10b-Qwen3-IMMv2-Persistent"] = {
        "params": imm_meta["params"],
        "gamma": float(best_g),
        "kappa": float(k_per),
        "temp_cal": float(t_per),
        "chi2_thresh": float(best_p_cfg[0]),
        "mdl_lam": float(best_p_cfg[1]),
        "mdl_auroc": float(te_per["mdl_auroc"]),
        "wall_clock_s": imm_meta["wall_clock_s"],
        "peak_vram_bytes": imm_meta["peak_vram_bytes"],
        "slices": score_propara_logits(test_rows, sc_per, held_entities, temp=1.0),
    }

    # X-Ray artifacts (test H_mid, whitened E_obs, action_id, next_state)
    imm_mdl.eval()
    with torch.no_grad():
        h_test_raw = cache["test"]["h_mid"].to(device=device, dtype=torch.float32)
        e_test_obs = imm_mdl.encode_e_obs_whitened(h_test_raw).cpu()
    xray_b1 = {
        "h_mid_test": cache["test"]["h_mid"].float().cpu(),
        "e_obs_test": e_test_obs,
        "next_state_test": cache["test"]["next_state"].cpu(),
        "action_id_test": cache["test"]["action_id"].cpu(),
        "propara_mdl_auroc": float(te_per["mdl_auroc"]),
    }
    del imm_mdl
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {"arms": arms_out, "xray_b1": xray_b1}
