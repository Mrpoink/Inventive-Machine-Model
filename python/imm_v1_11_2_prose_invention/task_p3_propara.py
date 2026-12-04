"""Task P3: Unsegmented ProPara Diagnostic Re-Check (including stationary NONE steps)."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from imm_v1_11_2_prose_invention.models import IMMv2ProParaP3, solve_gn_rls_p3
from imm_v1_11_2_prose_invention.stats_utils import (
    HMID_CACHE_DIR,
    auroc_score,
    count_trainable_params,
    effective_rank,
    fit_temperature_on_val,
    macro_f1,
    nll_acc_from_logits,
    seed_everything,
    snr_state_over_phrasing,
)

N_STATE = 3
STATE_ABSENT = 0


def _group_unsegmented_trajs(split_data: dict[str, Any]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for idx, (pid, ent, st) in enumerate(zip(split_data["para_ids"], split_data["participant_names"], split_data["steps"])):
        buckets[(str(pid), str(ent))].append((int(st), idx))

    def _key(k: tuple[str, str]) -> tuple[int, str, str]:
        pid, ent = k
        return (int(pid) if pid.isdigit() else 0, pid, ent)

    trajs: list[dict[str, Any]] = []
    for k in sorted(buckets.keys(), key=_key):
        items = sorted(buckets[k], key=lambda x: x[0])
        trajs.append({"para_id": k[0], "participant": k[1], "orig_indices": [i for _, i in items], "length": len(items)})
    return trajs


def _pack_trajs(split_data: dict[str, Any], device: torch.device) -> tuple[list[dict[str, Any]], torch.Tensor, torch.Tensor, torch.Tensor]:
    trajs = _group_unsegmented_trajs(split_data)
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


def _e_obs_supervised_vicreg_loss(
    model: IMMv2ProParaP3,
    e_raw: torch.Tensor,
    labels: torch.Tensor,
    temp: float = 0.25,
) -> torch.Tensor:
    """Supervised InfoNCE + linear state probe + VICReg variance/cov on Train E_obs (pre-detach)."""
    if e_raw.shape[0] < 8:
        return torch.zeros((), device=e_raw.device, dtype=e_raw.dtype)
    std = torch.sqrt(e_raw.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    centered = e_raw - e_raw.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / float(max(e_raw.shape[0] - 1, 1))
    cov_loss = ((cov - torch.diag(torch.diag(cov))) ** 2).sum() / float(e_raw.shape[1])

    z = F.normalize(e_raw, p=2, dim=-1)
    sim = (z @ z.T) / float(temp)
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    same = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    valid = same.any(dim=1)
    if bool(valid.any()):
        sim_m = sim.masked_fill(eye, -1e9)
        log_p = sim_m - torch.logsumexp(sim_m, dim=1, keepdim=True)
        nce = (-(log_p * same.float()).sum(dim=1) / same.float().sum(dim=1).clamp_min(1.0))[valid].mean()
    else:
        nce = torch.zeros((), device=e_raw.device, dtype=e_raw.dtype)

    probe_ce = F.cross_entropy(model.obs_probe(e_raw), labels)
    return 1.0 * var_loss + 0.3 * cov_loss + 1.5 * nce + 1.0 * probe_ce


@torch.no_grad()
def _infer_p3_rls(
    model: IMMv2ProParaP3,
    trajs: list[dict[str, Any]],
    h_pad: torch.Tensor,
    n_rows: int,
    *,
    persistent: bool,
    gamma: float,
    chi2_thresh: float = 10.0,
    mdl_lam: float = 0.0,
    cur_states_ext: np.ndarray | None = None,
    precomputed: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, Any]:
    model.eval()
    if precomputed is None:
        v0_all, g_all, y_obs_all = model.extract_base_trajectory(h_pad)
        Q = model.cayley_stages()
    else:
        v0_all, g_all, y_obs_all, Q = precomputed

    w_ro = model.readout.weight.detach()
    q_out, _ = torch.linalg.qr(w_ro.T)
    eye_k = torch.eye(model.d_m, device=h_pad.device, dtype=torch.float32)

    logits_out = np.zeros((n_rows, N_STATE), dtype=np.float64)
    dir_var_out = np.zeros((n_rows, N_STATE), dtype=np.float64)

    n_tr, t_max, _ = v0_all.shape
    m_b = torch.zeros(n_tr, model.d_m, device=h_pad.device)
    jtj_b = torch.zeros(n_tr, model.d_m, model.d_m, device=h_pad.device)
    l_seq = torch.zeros(n_tr, t_max, N_STATE, device=h_pad.device)
    dv_seq = torch.zeros(n_tr, t_max, N_STATE, device=h_pad.device)
    for t in range(t_max):
        if t > 0:
            m_b, jtj_b, _ = solve_gn_rls_p3(model, v0_all[:, :t], g_all[:, :t], y_obs_all[:, :t], Q, gamma=float(gamma), n_steps=1, init_m=m_b)
        v_h, jt = model.compose_and_jacobian(v0_all[:, t], g_all[:, t], m_b, Q, need_jac=True)
        assert jt is not None
        l_seq[:, t] = model.readout(v_h)
        cov_m = torch.linalg.inv(jtj_b + float(gamma) * eye_k.unsqueeze(0))
        wb = torch.einsum("cd,bdk->bck", w_ro, jt)
        dv_seq[:, t] = torch.sum((wb @ cov_m) * wb, dim=-1)

    l_np = l_seq.cpu().numpy().astype(np.float64)
    dv_np = dv_seq.cpu().numpy().astype(np.float64)
    for i, tr in enumerate(trajs):
        for t, orig_idx in enumerate(tr["orig_indices"]):
            logits_out[orig_idx] = l_np[i, t]
            dir_var_out[orig_idx] = dv_np[i, t]

    if not persistent:
        return {"logits": logits_out, "dir_var": dir_var_out, "mdl_auroc": 0.5}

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
            v_pred0, jac0 = model.compose_and_jacobian(v0_i[:, 0], g_i[:, 0], m_p.unsqueeze(0), Q, need_jac=True)
            assert jac0 is not None
            err_q = ((y_i[:, 0] - v_pred0) @ q_out).squeeze(0)
            cov_p = torch.linalg.inv(jtj_p + float(gamma) * eye_k)
            jac_q = q_out.T @ jac0.squeeze(0)
            s_q = 0.5 * torch.eye(N_STATE, device=h_pad.device) + jac_q @ cov_p @ jac_q.T
            chi2_b = float((err_q @ torch.linalg.solve(s_q, err_q)).item())
            s_obs0 = int(model.readout(y_i[:, 0]).argmax(dim=-1).item())
            dm0 = float(
                F.log_softmax(model.readout(v_pred0), dim=-1)[0, s_obs0].item()
                - F.log_softmax(model.readout(v0_i[:, 0]), dim=-1)[0, s_obs0].item()
            )
            mdl_scores.append(dm0)
            if cur_states_ext is not None:
                mdl_labels.append(0 if int(cur_states_ext[tr["orig_indices"][0]]) == STATE_ABSENT else 1)
            if chi2_b <= float(chi2_thresh) and dm0 > float(mdl_lam):
                use_prior = True

        if use_prior:
            jtj_pr, u_pr, m_pr = persist[ent]
            jtj_c, u_c, m_c = jtj_pr.unsqueeze(0), u_pr.unsqueeze(0), m_pr.unsqueeze(0)
        else:
            jtj_c = torch.zeros(1, model.d_m, model.d_m, device=h_pad.device)
            u_c = torch.zeros(1, model.d_m, device=h_pad.device)
            m_c = torch.zeros(1, model.d_m, device=h_pad.device)

        para_mdls: list[float] = []
        for t, orig_idx in enumerate(tr["orig_indices"]):
            if t > 0:
                m_c, jtj_c, u_c = solve_gn_rls_p3(
                    model, v0_i[:, :t], g_i[:, :t], y_i[:, :t], Q, gamma=float(gamma), n_steps=1,
                    init_m=m_c, init_jtj=jtj_pr.unsqueeze(0) if use_prior else None, init_u=u_pr.unsqueeze(0) if use_prior else None,
                )
                s_obs_t = int(model.readout(y_i[:, t]).argmax(dim=-1).item())
                v_tmp, _ = model.compose_and_jacobian(v0_i[:, t], g_i[:, t], m_c, Q, need_jac=False)
                dm = float(
                    F.log_softmax(model.readout(v_tmp), dim=-1)[0, s_obs_t].item()
                    - F.log_softmax(model.readout(v0_i[:, t]), dim=-1)[0, s_obs_t].item()
                )
                para_mdls.append(dm)
                mdl_scores.append(dm)
                if cur_states_ext is not None:
                    mdl_labels.append(0 if int(cur_states_ext[orig_idx]) == STATE_ABSENT else 1)
            v_h, jt = model.compose_and_jacobian(v0_i[:, t], g_i[:, t], m_c, Q, need_jac=True)
            assert jt is not None
            logits_out[orig_idx] = model.readout(v_h)[0].cpu().numpy().astype(np.float64)
            cov_m = torch.linalg.inv(jtj_c[0] + float(gamma) * eye_k)
            wb = w_ro @ jt[0]
            dir_var_out[orig_idx] = torch.sum((wb @ cov_m) * wb, dim=-1).cpu().numpy().astype(np.float64)

        if not para_mdls or float(np.mean(para_mdls)) > float(mdl_lam):
            persist[ent] = (jtj_c[0].clone(), u_c[0].clone(), m_c[0].clone())

    mdl_auroc = auroc_score(np.asarray(mdl_scores), np.asarray(mdl_labels)) if (mdl_scores and mdl_labels) else 0.5
    return {"logits": logits_out, "dir_var": dir_var_out, "mdl_auroc": float(mdl_auroc)}


def run_task_p3_propara(
    seed: int,
    gates: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    cache = torch.load(HMID_CACHE_DIR / "propara_p3_hmid.pt", map_location="cpu", weights_only=False)
    held_ents = set(cache["meta"]["held_entities"])

    tr_trajs, tr_h, tr_ny, tr_mask = _pack_trajs(cache["train"], device)
    dev_trajs, dev_h, dev_ny, dev_mask = _pack_trajs(cache["dev"], device)
    test_trajs, test_h, test_ny, test_mask = _pack_trajs(cache["test"], device)

    dev_targets = cache["dev"]["next_state"].numpy()
    test_targets = cache["test"]["next_state"].numpy()
    test_cur = cache["test"]["cur_state"].numpy()
    test_held_mask = np.asarray([e in held_ents for e in cache["test"]["participant_names"]], dtype=bool)

    seed_everything(int(seed) * 100 + 41)
    model = IMMv2ProParaP3(d_in=int(gates["qwen_hidden_size"]), d_model=int(gates["p3_d_model"]), d_m=int(gates["d_m"]), n_classes=N_STATE).to(device)
    pinfo = count_trainable_params(model)
    assert int(gates["p3_param_lo"]) <= pinfo["trainable"] <= int(gates["p3_param_hi"])

    epochs = int(gates["p3_epochs"])
    bs = int(gates["p3_batch_trajs"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(gates["p3_lr"]), weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(gates["p3_lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 100 + 41)

    best_nll = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(tr_h.shape[0], generator=gen).to(device)
        for s0 in range(0, tr_h.shape[0], bs):
            idx = perm[s0 : s0 + bs]
            hb, nyb, mkb = tr_h[idx], tr_ny[idx], tr_mask[idx]
            e_raw = model.encode_e_obs_raw(hb[mkb])
            loss_obs = _e_obs_supervised_vicreg_loss(model, e_raw, nyb[mkb])

            v0, g, y_obs = model.extract_base_trajectory(hb)
            Q = model.cayley_stages()
            t_pre = max(1, hb.shape[1] // 2)
            g_pre = g[:, :t_pre] * mkb[:, :t_pre].unsqueeze(-1).float()
            m_star, _, _ = solve_gn_rls_p3(model, v0[:, :t_pre], g_pre, y_obs[:, :t_pre], Q, gamma=1.0, n_steps=2)
            v_hat, _ = model.compose_and_jacobian(v0, g, m_star.unsqueeze(1).expand(-1, hb.shape[1], -1), Q, need_jac=False)
            logits = model.readout(v_hat)

            loss = F.cross_entropy(logits[mkb], nyb[mkb]) + 0.8 * loss_obs + 0.25 * F.mse_loss(y_obs[mkb], v_hat[mkb].detach()) + 0.002 * (m_star ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v0_d, _, _ = model.extract_base_trajectory(dev_h)
            dnll = float(F.cross_entropy(model.readout(v0_d)[dev_mask], dev_ny[dev_mask]).item())
            if dnll < best_nll:
                best_nll = dnll
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        pre_dev = (*model.extract_base_trajectory(dev_h), model.cayley_stages())
        pre_test = (*model.extract_base_trajectory(test_h), model.cayley_stages())

    def _tune_cal(dev_lg: np.ndarray, dev_dv: np.ndarray) -> tuple[float, float]:
        centered = dev_lg - np.mean(dev_lg, axis=-1, keepdims=True)
        best_n, best = float("inf"), (1.0, 0.0)
        for kp in gates["p3_kappa_grid"]:
            sc = centered / np.sqrt(1.0 + float(kp) * np.maximum(dev_dv, 0.0))
            t_s = fit_temperature_on_val(sc, dev_targets, temp_grid=np.geomspace(0.25, 8.0, 31))
            n_c, _ = nll_acc_from_logits(sc / t_s, dev_targets)
            if n_c < best_n:
                best_n, best = n_c, (float(t_s), float(kp))
        return best

    best_g, best_g_nll = 1.0, float("inf")
    for gc in gates["p3_gamma_grid"]:
        dr = _infer_p3_rls(model, dev_trajs, dev_h, len(dev_targets), persistent=False, gamma=float(gc), precomputed=pre_dev)
        tc, kc = _tune_cal(dr["logits"], dr["dir_var"])
        sc = (dr["logits"] - np.mean(dr["logits"], axis=-1, keepdims=True)) / np.sqrt(1.0 + kc * np.maximum(dr["dir_var"], 0.0)) / tc
        nc, _ = nll_acc_from_logits(sc, dev_targets)
        if nc < best_g_nll:
            best_g_nll, best_g = nc, float(gc)

    best_p_cfg, best_p_nll = (10.0, 0.0), float("inf")
    for c2 in gates["p3_chi2_thresh_grid"]:
        for ml in gates["p3_mdl_lam_grid"]:
            dp = _infer_p3_rls(model, dev_trajs, dev_h, len(dev_targets), persistent=True, gamma=best_g, chi2_thresh=float(c2), mdl_lam=float(ml), precomputed=pre_dev)
            tc, kc = _tune_cal(dp["logits"], dp["dir_var"])
            sc = (dp["logits"] - np.mean(dp["logits"], axis=-1, keepdims=True)) / np.sqrt(1.0 + kc * np.maximum(dp["dir_var"], 0.0)) / tc
            nc, _ = nll_acc_from_logits(sc, dev_targets)
            if nc < best_p_nll:
                best_p_nll, best_p_cfg = nc, (float(c2), float(ml))

    d_per = _infer_p3_rls(model, dev_trajs, dev_h, len(dev_targets), persistent=True, gamma=best_g, chi2_thresh=best_p_cfg[0], mdl_lam=best_p_cfg[1], precomputed=pre_dev)
    t_per, k_per = _tune_cal(d_per["logits"], d_per["dir_var"])
    te_per = _infer_p3_rls(model, test_trajs, test_h, len(test_targets), persistent=True, gamma=best_g, chi2_thresh=best_p_cfg[0], mdl_lam=best_p_cfg[1], cur_states_ext=test_cur, precomputed=pre_test)
    sc_per = (te_per["logits"] - np.mean(te_per["logits"], axis=-1, keepdims=True)) / np.sqrt(1.0 + k_per * np.maximum(te_per["dir_var"], 0.0)) / t_per

    all_nll, all_acc = nll_acc_from_logits(sc_per, test_targets)
    held_nll, held_acc = nll_acc_from_logits(sc_per[test_held_mask], test_targets[test_held_mask])
    held_f1 = macro_f1(np.argmax(sc_per[test_held_mask], axis=-1), test_targets[test_held_mask], N_STATE)

    with torch.no_grad():
        e_test = model.encode_e_obs_whitened(cache["test"]["h_mid"].to(device=device, dtype=torch.float32)).cpu()
    snr_val = snr_state_over_phrasing(e_test, cache["test"]["next_state"])
    erank_val = effective_rank(e_test)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "params": pinfo,
        "wall_clock_s": float(time.perf_counter() - t0),
        "overall_acc": float(all_acc),
        "overall_nll": float(all_nll),
        "held_acc": float(held_acc),
        "held_nll": float(held_nll),
        "held_macro_f1": float(held_f1),
        "mdl_auroc": float(te_per["mdl_auroc"]),
        "snr_state_over_phrasing": float(snr_val),
        "e_obs_erank": float(erank_val),
    }
