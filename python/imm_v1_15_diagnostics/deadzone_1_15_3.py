"""Stage 1.15:3 Interior Dead-Zone & Action-Blindness Localization X-Ray (Zero Retraining)."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.managers import parse_surface_stream
from imm_v1_11_1_stress.models import D_STATE, N_OPS, N_STATES
from imm_v1_11_1_stress.stats_utils import nll_acc_from_logits
from imm_v1_11_1_stress.worlds_stress import ALL_Z, _step_by_law, prepare_stress_inputs
from imm_v1_12_tournament.managers_1_12 import mackay_pi8_logits
from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel


@torch.no_grad()
def _trace_t4_n7_internals(
    model: AffineMonoidNapkinModel,
    inputs: dict[str, Any],
    qo_t4: dict[str, Any],
) -> dict[str, Any]:
    """Run T4 + N7 strictly no-grad and capture v_hat, u_seq, rho, mu, logits_raw, and logit_var."""
    stream_tokens = inputs["stream_tokens"]
    reset_mask = inputs["reset_mask"]
    dev = stream_tokens.device
    dtype = torch.float32
    b, t_len, _ = stream_tokens.shape
    k_stages = int(model.k_stages)
    k_cab = 8
    gamma, damping, n_iters = 0.3, 0.02, 3

    v_seq, u_seq = model.encode_dual(stream_tokens)
    sf = model.step_features(u_seq)
    surf = parse_surface_stream(stream_tokens.cpu().numpy())
    has_obs, has_it, prim_h, chs = surf["has_obs"], surf["has_it"], surf["primary_h"], surf["clause_hs"]
    rm_cpu = reset_mask.cpu().numpy()

    p_out = qo_t4["p_out"].to(device=dev, dtype=dtype)
    w_out = model.readout.weight.detach().to(dtype=dtype)
    sig2_8 = float(qo_t4["sigma2_8"])
    eye_k = torch.eye(k_stages, device=dev, dtype=dtype)
    eye_8 = torch.eye(N_STATES, device=dev, dtype=dtype)
    p_ctx = torch.zeros(k_stages, device=dev, dtype=dtype)
    p_ctx[4:6] = 1.0
    n_hyp = 4
    oct_init = torch.tensor(
        [
            [0.0] * k_stages,
            [0.6 if (j % 2 == 0) else -0.6 for j in range(k_stages)],
            [0.6 if ((j // 2) % 2 == 0) else -0.6 for j in range(k_stages)],
            [-0.6 if (j % 2 == 0) else 0.6 for j in range(k_stages)],
        ],
        device=dev, dtype=dtype,
    )

    mu_slots = oct_init.view(1, 1, n_hyp, k_stages).expand(b, k_cab, n_hyp, k_stages).clone()
    lam_slots = (gamma * eye_k).view(1, 1, 1, k_stages, k_stages).expand(b, k_cab, n_hyp, k_stages, k_stages).clone()
    oct_loglik = torch.zeros(b, k_cab, n_hyp, device=dev, dtype=dtype)
    g_bar = torch.zeros(b, k_cab, k_stages, device=dev, dtype=dtype)
    drawer_handle = np.full((b, k_cab), -1, dtype=np.int64)
    w_assoc = np.zeros((b, k_cab, k_cab), dtype=np.float64)
    it_loglik = np.zeros((b, k_cab), dtype=np.float64)
    in_it_prev = np.zeros((b,), dtype=bool)
    last_exp = np.zeros((b,), dtype=np.int64)
    act_d = np.zeros((b,), dtype=np.int64)

    v_hat_seq = torch.zeros(b, t_len, D_STATE, device=dev, dtype=dtype)
    rho_seq = torch.zeros(b, t_len, k_stages, device=dev, dtype=dtype)
    mu_seq = torch.zeros(b, t_len, k_stages, device=dev, dtype=dtype)
    logits_op = torch.zeros(b, t_len, N_STATES, device=dev, dtype=dtype)
    logit_var = torch.zeros(b, t_len, N_STATES, device=dev, dtype=dtype)

    v_in_prev = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    v_pred_prev = torch.zeros(b, D_STATE, device=dev, dtype=dtype)
    jac_prev = torch.zeros(b, D_STATE, k_stages, device=dev, dtype=dtype)
    hinv_prev = (eye_k / gamma).unsqueeze(0).expand(b, k_stages, k_stages).clone()

    def _assign(bi: int, hid: int) -> int:
        for d in range(k_cab):
            if drawer_handle[bi, d] == hid:
                return d
        for d in range(k_cab):
            if drawer_handle[bi, d] < 0:
                drawer_handle[bi, d] = hid
                mu_slots[bi, d] = oct_init
                lam_slots[bi, d] = (gamma * eye_k).unsqueeze(0).expand(n_hyp, k_stages, k_stages)
                oct_loglik[bi, d].zero_()
                g_bar[bi, d].zero_()
                return d
        tr = torch.diagonal(lam_slots[bi, :, 0], dim1=-2, dim2=-1).sum(-1).cpu().numpy()
        ev = int(np.argmin(tr))
        drawer_handle[bi, ev] = hid
        mu_slots[bi, ev] = oct_init
        lam_slots[bi, ev] = (gamma * eye_k).unsqueeze(0).expand(n_hyp, k_stages, k_stages)
        oct_loglik[bi, ev].zero_()
        g_bar[bi, ev].zero_()
        w_assoc[bi, ev, :] = 0.0
        w_assoc[bi, :, ev] = 0.0
        return ev

    for t in range(t_len):
        if t > 0:
            cont = [bi for bi in range(b) if (not rm_cpu[bi, t]) and has_obs[bi, t]]
            if cont:
                ct = torch.tensor(cont, device=dev, dtype=torch.long)
                err_c = v_seq[ct, t] - v_pred_prev[ct]
                e8 = err_c @ p_out.T
                j8 = torch.einsum("sd,bdk->bsk", p_out, jac_prev[ct])
                s_m = sig2_8 * (eye_8.unsqueeze(0) + torch.einsum("bsk,bkl,btl->bst", j8, hinv_prev[ct], j8))
                sol8 = torch.linalg.solve(s_m, e8.unsqueeze(-1)).squeeze(-1)
                maha_v = (e8 * sol8).sum(dim=-1).clamp_min(0.0).cpu().numpy()
                g_hat = F.normalize(torch.einsum("bdk,bd->bk", jac_prev[ct], err_c), p=2, dim=-1, eps=1e-6)
            else:
                maha_v = np.zeros((0,))
                g_hat = torch.zeros((0, k_stages), device=dev)

            ub, ud, uw = [], [], []
            for ip, bi in enumerate(cont):
                dp = int(act_d[bi])
                if has_it[bi, t - 1]:
                    occ = [d for d in range(k_cab) if drawer_handle[bi, d] >= 0]
                    if occ:
                        ot = torch.tensor(occ, device=dev, dtype=torch.long)
                        bh = oct_loglik[bi, ot].argmax(dim=-1)
                        v0o = torch.bmm(sf["a0"][bi : bi + 1, t - 1].expand(len(occ), -1, -1), v_in_prev[bi : bi + 1].expand(len(occ), -1).unsqueeze(-1)).squeeze(-1)
                        vc, jc = model.apply_monoid_and_jacobian(
                            v0o, sf["alpha"][bi : bi + 1, t - 1].expand(len(occ), -1), sf["erase_g"][bi : bi + 1, t - 1].expand(len(occ), -1),
                            sf["p_anc"][bi : bi + 1, t - 1].expand(len(occ), -1, -1), mu_slots[bi, ot, bh], sf["gens"],
                        )
                        ec8 = (v_seq[bi : bi + 1, t] - vc) @ p_out.T
                        jc8 = torch.einsum("sd,odk->osk", p_out, jc)
                        li = torch.linalg.solve(lam_slots[bi, ot, bh] + damping * eye_k, eye_k.unsqueeze(0))
                        sc = sig2_8 * (eye_8.unsqueeze(0) + torch.einsum("osk,okl,otl->ost", jc8, li, jc8))
                        mh = (ec8 * torch.linalg.solve(sc, ec8.unsqueeze(-1)).squeeze(-1)).sum(-1).cpu().numpy()
                        for oi, docc in enumerate(occ):
                            it_loglik[bi, docc] -= 0.5 * float(mh[oi])
                        dp = occ[int(np.argmax([it_loglik[bi, docc] for docc in occ]))]

                sw = float(12.0 / (4.0 + float(maha_v[ip])))
                cg = float((g_bar[bi, dp] * g_hat[ip]).sum().item())
                lc = math.exp(-2.5 * max(0.0, cg - 0.35))
                lam_slots[bi, dp] = gamma * eye_k.unsqueeze(0) + float(lc) * (lam_slots[bi, dp] - gamma * eye_k.unsqueeze(0))
                g_bar[bi, dp] = 0.7 * g_bar[bi, dp] + 0.3 * g_hat[ip]
                ub.append(bi)
                ud.append(dp)
                uw.append(sw)

            if ub:
                ubt, udt, uwt = torch.tensor(ub, device=dev), torch.tensor(ud, device=dev), torch.tensor(uw, device=dev, dtype=dtype)
                nu = len(ub)
                ue = ubt.unsqueeze(1).expand(nu, n_hyp).reshape(nu * n_hyp)
                we = uwt.unsqueeze(1).expand(nu, n_hyp).reshape(nu * n_hyp)
                mc = mu_slots[ubt, udt].reshape(nu * n_hyp, k_stages).clone()
                lp = lam_slots[ubt, udt].reshape(nu * n_hyp, k_stages, k_stages).clone()
                mp = mc.clone()
                v0u = torch.bmm(sf["a0"][ue, t - 1], v_in_prev[ue].unsqueeze(-1)).squeeze(-1)
                for _ in range(n_iters):
                    vp, jac = model.apply_monoid_and_jacobian(
                        v0u, sf["alpha"][ue, t - 1], sf["erase_g"][ue, t - 1], sf["p_anc"][ue, t - 1], mc, sf["gens"]
                    )
                    jw = jac * we.sqrt().view(-1, 1, 1)
                    ln = lp + torch.einsum("ndk,ndl->nkl", jw, jw)
                    rhs = torch.einsum("ndk,nd->nk", jac * we.view(-1, 1, 1), v_seq[ue, t] - vp) - torch.bmm(lp, (mc - mp).unsqueeze(-1)).squeeze(-1)
                    mc = (mc + torch.linalg.solve(ln + damping * eye_k.unsqueeze(0), rhs.unsqueeze(-1)).squeeze(-1)).clamp(-8.0, 8.0)
                vpf, jf = model.apply_monoid_and_jacobian(
                    v0u, sf["alpha"][ue, t - 1], sf["erase_g"][ue, t - 1], sf["p_anc"][ue, t - 1], mc, sf["gens"]
                )
                jwf = jf * we.sqrt().view(-1, 1, 1)
                mu_slots[ubt, udt] = mc.view(nu, n_hyp, k_stages)
                lam_slots[ubt, udt] = (lp + torch.einsum("ndk,ndl->nkl", jwf, jwf)).view(nu, n_hyp, k_stages, k_stages)
                oct_loglik[ubt, udt] -= 0.5 * ((v_seq[ue, t] - vpf) ** 2).sum(-1).view(nu, n_hyp) / max(sig2_8, 1e-3)

        for bi in range(b):
            if has_it[bi, t]:
                if not in_it_prev[bi]:
                    it_loglik[bi].fill(0.0)
                in_it_prev[bi] = True
                occ = [d for d in range(k_cab) if drawer_handle[bi, d] >= 0]
                dsel = occ[int(np.argmax([it_loglik[bi, dc] for dc in occ]))] if ((t > 0) and (not rm_cpu[bi, t]) and occ and has_it[bi, t - 1]) else int(last_exp[bi])
                act_d[bi] = dsel
            else:
                in_it_prev[bi] = False
                ds = [_assign(bi, h) for h in chs[bi][t]]
                if len(ds) >= 2:
                    for i in range(len(ds)):
                        for j in range(i + 1, len(ds)):
                            w_assoc[bi, ds[i], ds[j]] += 1.0
                            w_assoc[bi, ds[j], ds[i]] += 1.0
                ph = int(prim_h[bi, t])
                dsel = _assign(bi, ph) if ph >= 0 else int(last_exp[bi])
                act_d[bi] = dsel
                last_exp[bi] = dsel

        at = torch.tensor(act_d, device=dev, dtype=torch.long)
        bi_t = torch.arange(b, device=dev)
        ow = torch.softmax(oct_loglik[bi_t, at], dim=-1)
        bh = ow.argmax(dim=-1)
        mc = torch.einsum("bh,bhk->bk", ow, mu_slots[bi_t, at])
        lc = lam_slots[bi_t, at, bh]

        wt = torch.tensor(w_assoc, device=dev, dtype=dtype)[bi_t, at]
        wn = wt / wt.sum(-1, keepdim=True).clamp_min(1.0)
        ha = (wt.sum(-1) > 0).to(dtype).view(b, 1)
        lxa = torch.einsum("bd,bdkl->bkl", wn, lam_slots[:, :, 0])
        exa = torch.einsum("bd,bdk->bk", wn, torch.einsum("bdkl,bdl->bdk", lam_slots[:, :, 0], mu_slots[:, :, 0]))
        leff = lc * (1.0 - p_ctx.view(1, 1, k_stages) * p_ctx.view(1, k_stages, 1)) + 0.5 * (lc + lxa) * p_ctx.view(1, 1, k_stages) * p_ctx.view(1, k_stages, 1)
        eeff = torch.bmm(lc, mc.unsqueeze(-1)).squeeze(-1) * (1.0 - p_ctx.view(1, k_stages)) + 0.5 * (torch.bmm(lc, mc.unsqueeze(-1)).squeeze(-1) + exa) * p_ctx.view(1, k_stages)
        mc = torch.where(ha > 0, torch.linalg.solve(leff + damping * eye_k.unsqueeze(0), eeff.unsqueeze(-1)).squeeze(-1), mc)
        lc = torch.where(ha.unsqueeze(-1) > 0, leff, lc)

        fit = torch.tensor([bool(has_it[bi, t] and (t == 0 or not has_it[bi, t - 1])) for bi in range(b)], device=dev, dtype=torch.bool)
        mc = torch.where(fit.unsqueeze(-1), torch.zeros_like(mc), mc)

        obst = torch.tensor(has_obs[:, t], device=dev, dtype=torch.bool)
        vin = v_seq[:, 0] if t == 0 else torch.where((obst | reset_mask[:, t]).unsqueeze(-1), v_seq[:, t], v_hat_seq[:, t - 1])
        v0t = torch.bmm(sf["a0"][:, t], vin.unsqueeze(-1)).squeeze(-1)
        vht, jact = model.apply_monoid_and_jacobian(v0t, sf["alpha"][:, t], sf["erase_g"][:, t], sf["p_anc"][:, t], mc, sf["gens"])
        th_m = torch.tanh(mc)
        rho_t = sf["erase_g"][:, t] * (th_m * th_m)
        hinvt = torch.linalg.solve(lc + damping * eye_k.unsqueeze(0), eye_k.unsqueeze(0))

        v_hat_seq[:, t] = vht
        rho_seq[:, t] = rho_t
        mu_seq[:, t] = mc
        logits_op[:, t] = model.readout(vht)
        j_lg = torch.einsum("cd,bdk->bck", w_out, jact)
        logit_var[:, t] = torch.einsum("bck,bkl,bcl->bc", j_lg, hinvt, j_lg).clamp_min(0.0)

        v_in_prev, v_pred_prev, jac_prev, hinv_prev = vin, vht, jact, hinvt

    logits_raw = model.forward_kv_head(v_hat_seq, reset_mask, logits_op)
    logits_cal = mackay_pi8_logits(logits_raw.cpu().numpy(), logit_var.cpu().numpy())
    return {
        "v_seq": v_seq,
        "u_seq": u_seq,
        "v_hat_seq": v_hat_seq,
        "rho_seq": rho_seq,
        "mu_seq": mu_seq,
        "logits_raw": logits_raw,
        "logit_var": logit_var,
        "logits_cal": logits_cal,
    }


def _effective_rank(x: torch.Tensor) -> float:
    """Spectral effective rank exp(H(s^2 / sum(s^2))) of [N, D] representations."""
    if x.shape[0] < 2:
        return 1.0
    xc = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(xc)
    p = (s ** 2) / (s ** 2).sum().clamp_min(1e-12)
    p = p[p > 1e-12]
    return float(torch.exp(-(p * p.log()).sum()).item())


def _fit_ridge_classifier(x_tr: torch.Tensor, y_tr: torch.Tensor, n_cls: int, reg: float = 1e-1) -> torch.Tensor:
    """Closed-form ridge regression [D+1, n_cls] fit strictly on train split."""
    ones = x_tr.new_ones(x_tr.shape[0], 1)
    xb = torch.cat([x_tr, ones], dim=-1).to(dtype=torch.float64)
    yt = F.one_hot(y_tr.long(), num_classes=n_cls).to(dtype=torch.float64)
    eye = torch.eye(xb.shape[1], device=xb.device, dtype=torch.float64)
    eye[-1, -1] = 0.0
    w = torch.linalg.solve(xb.T @ xb + float(reg) * eye, xb.T @ yt)
    return w.to(dtype=x_tr.dtype)


def _eval_ridge_acc(w: torch.Tensor, x_te: torch.Tensor, y_te: torch.Tensor) -> float:
    if x_te.shape[0] == 0:
        return 0.0
    xb = torch.cat([x_te, x_te.new_ones(x_te.shape[0], 1)], dim=-1)
    preds = (xb @ w).argmax(dim=-1)
    return float((preds == y_te).float().mean().item())


def _pairwise_distinct_cos(vecs: torch.Tensor, st: np.ndarray) -> float:
    n = vecs.shape[0]
    if n < 2:
        return 0.0
    vn = F.normalize(vecs, p=2, dim=-1, eps=1e-6)
    sim = (vn @ vn.T).cpu().numpy()
    diff_m = (st[:, None] != st[None, :])
    return float(sim[diff_m].mean()) if diff_m.any() else 0.0


def _bayes_marginal_action_ceiling(s2_split: Any) -> float:
    """Exact marginal P(a_t | s_t, s_{t+1}) accuracy ceiling on S2 valid transitions."""
    all_z = tuple(itertools.product((0, 1), repeat=4))
    counts = np.zeros((N_STATES, N_STATES, 9), dtype=np.float64)
    act_prior = np.zeros((9,), dtype=np.float64)
    for a in range(6):
        act_prior[a] = 0.82 / 6.0
    act_prior[8] = 0.18
    for law in range(3):
        for z in all_z:
            for s in range(N_STATES):
                for a in (0, 1, 2, 3, 4, 5, 8):
                    sn = _step_by_law(s, a, z, law)
                    counts[s, sn, a] += act_prior[a]

    best_a = counts.argmax(axis=-1)
    hits, tot = 0, 0
    for bi in range(s2_split.targets.shape[0]):
        for t in range(s2_split.targets.shape[1]):
            if not s2_split.valid_mask[bi, t]:
                continue
            s_cur = int(s2_split.states[bi, t])
            s_nxt = int(s2_split.targets[bi, t])
            a_gt = int(s2_split.actions[bi, t])
            if int(best_a[s_cur, s_nxt]) == a_gt:
                hits += 1
            tot += 1
    return float(hits / max(tot, 1))


def run_deadzone_xray_1_15_3(
    t4_model: AffineMonoidNapkinModel,
    suite: dict[str, dict[str, Any]],
    qo_t4: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Run 1.15:3 zero-retrain interior dead-zone & action-blindness localization X-ray."""
    for p in t4_model.parameters():
        assert not p.requires_grad, "T4 parameters must have requires_grad=False"
    t4_model.eval()

    proto32 = F.normalize(t4_model.readout.weight.detach(), p=2, dim=-1, eps=1e-6)  # [8, 32]
    p_out = qo_t4["p_out"].to(device=device, dtype=torch.float32)  # [8, 32]
    proto8 = F.normalize(t4_model.readout.weight.detach() @ p_out.T, p=2, dim=-1, eps=1e-6)  # [8, 8]

    s4_tr_sp, s4_te_sp = suite["S4"]["train"], suite["S4"]["test"]
    s2_tr_sp, s2_te_sp = suite["S2"]["train"], suite["S2"]["test"]

    s4_tr_in = prepare_stress_inputs(s4_tr_sp, device)
    s4_te_in = prepare_stress_inputs(s4_te_sp, device)
    s2_tr_in = prepare_stress_inputs(s2_tr_sp, device)
    s2_te_in = prepare_stress_inputs(s2_te_sp, device)

    s4_tr = _trace_t4_n7_internals(t4_model, s4_tr_in, qo_t4)
    s4_te = _trace_t4_n7_internals(t4_model, s4_te_in, qo_t4)
    s2_tr = _trace_t4_n7_internals(t4_model, s2_tr_in, qo_t4)
    s2_te = _trace_t4_n7_internals(t4_model, s2_te_in, qo_t4)

    # 1. Step-by-step curve on S4 silent steps (dt = 0..11 starting at t_abs = 4)
    s4_curve: list[dict[str, Any]] = []
    s0_tr_lbl = torch.tensor(s4_tr_sp.states[:, 4], device=device, dtype=torch.long)
    s0_te_lbl = torch.tensor(s4_te_sp.states[:, 4], device=device, dtype=torch.long)

    for dt in range(13):
        t_abs = 4 + dt
        if t_abs >= s4_te_sp.valid_mask.shape[1]:
            break
        vm_tr = torch.tensor(s4_tr_sp.valid_mask[:, t_abs], device=device, dtype=torch.bool)
        vm_te = torch.tensor(s4_te_sp.valid_mask[:, t_abs], device=device, dtype=torch.bool)
        if int(vm_te.sum().item()) < 4:
            continue

        vh_te = s4_te["v_hat_seq"][vm_te, t_abs]
        vh_tr = s4_tr["v_hat_seq"][vm_tr, t_abs]
        rh_te = s4_te["rho_seq"][vm_te, t_abs]

        vn32 = F.normalize(vh_te, p=2, dim=-1, eps=1e-6)
        d2_32 = (2.0 - 2.0 * torch.matmul(vn32, proto32.T).max(dim=-1).values).clamp_min(0.0)
        vn8 = F.normalize(vh_te @ p_out.T, p=2, dim=-1, eps=1e-6)
        d2_8 = (2.0 - 2.0 * torch.matmul(vn8, proto8.T).max(dim=-1).values).clamp_min(0.0)

        w_s0 = _fit_ridge_classifier(vh_tr, s0_tr_lbl[vm_tr], N_STATES, reg=1.0)
        y_st_tr = torch.tensor(s4_tr_sp.targets[:, t_abs], device=device, dtype=torch.long)[vm_tr]
        y_st_te = torch.tensor(s4_te_sp.targets[:, t_abs], device=device, dtype=torch.long)[vm_te]
        w_st = _fit_ridge_classifier(vh_tr, y_st_tr, N_STATES, reg=1.0)

        ro_preds = s4_te["logits_cal"][vm_te.cpu().numpy(), t_abs].argmax(axis=-1)
        ro_acc = float((ro_preds == y_st_te.cpu().numpy()).mean())

        s4_curve.append({
            "dt": int(dt),
            "t_abs": int(t_abs),
            "n_valid": int(vm_te.sum().item()),
            "state_norm": float(torch.linalg.vector_norm(vh_te, dim=-1).mean().item()),
            "mean_rho": float(rh_te.mean().item()),
            "pairwise_cos": _pairwise_distinct_cos(vh_te, s4_te_sp.targets[vm_te.cpu().numpy(), t_abs]),
            "eff_rank": _effective_rank(vh_te),
            "octant_wall_collision_rate": float((d2_32 > 0.45).float().mean().item()),
            "readout8_wall_collision_rate": float((d2_8 > 0.45).float().mean().item()),
            "s0_retention_acc": _eval_ridge_acc(w_s0, vh_te, s0_te_lbl[vm_te]),
            "st_linear_probe_acc": _eval_ridge_acc(w_st, vh_te, y_st_te),
            "st_readout_acc": ro_acc,
        })

    # 2. Step-by-step curve on S2 steps (t = 0..12)
    s2_curve: list[dict[str, Any]] = []
    for t in range(13):
        if t >= s2_te_sp.valid_mask.shape[1]:
            break
        vm_tr = torch.tensor(s2_tr_sp.valid_mask[:, t], device=device, dtype=torch.bool)
        vm_te = torch.tensor(s2_te_sp.valid_mask[:, t], device=device, dtype=torch.bool)
        if int(vm_te.sum().item()) < 4:
            continue
        vh_te = s2_te["v_hat_seq"][vm_te, t]
        vh_tr = s2_tr["v_hat_seq"][vm_tr, t]
        rh_te = s2_te["rho_seq"][vm_te, t]

        vn32 = F.normalize(vh_te, p=2, dim=-1, eps=1e-6)
        d2_32 = (2.0 - 2.0 * torch.matmul(vn32, proto32.T).max(dim=-1).values).clamp_min(0.0)
        vn8 = F.normalize(vh_te @ p_out.T, p=2, dim=-1, eps=1e-6)
        d2_8 = (2.0 - 2.0 * torch.matmul(vn8, proto8.T).max(dim=-1).values).clamp_min(0.0)

        y_st_tr = torch.tensor(s2_tr_sp.targets[:, t], device=device, dtype=torch.long)[vm_tr]
        y_st_te = torch.tensor(s2_te_sp.targets[:, t], device=device, dtype=torch.long)[vm_te]
        w_st = _fit_ridge_classifier(vh_tr, y_st_tr, N_STATES, reg=1.0)
        ro_preds = s2_te["logits_cal"][vm_te.cpu().numpy(), t].argmax(axis=-1)
        s2_curve.append({
            "t": int(t),
            "n_valid": int(vm_te.sum().item()),
            "state_norm": float(torch.linalg.vector_norm(vh_te, dim=-1).mean().item()),
            "mean_rho": float(rh_te.mean().item()),
            "pairwise_cos": _pairwise_distinct_cos(vh_te, s2_te_sp.targets[vm_te.cpu().numpy(), t]),
            "eff_rank": _effective_rank(vh_te),
            "octant_wall_collision_rate": float((d2_32 > 0.45).float().mean().item()),
            "readout8_wall_collision_rate": float((d2_8 > 0.45).float().mean().item()),
            "st_linear_probe_acc": _eval_ridge_acc(w_st, vh_te, y_st_te),
            "st_readout_acc": float((ro_preds == y_st_te.cpu().numpy()).mean()),
        })

    # 3. Post-hoc sphere renormalization comparison (raw vs sphere_renorm)
    with torch.no_grad():
        def _renorm_eval(tr_d: dict[str, Any], sp: Any) -> dict[str, float]:
            vh_ren = F.normalize(tr_d["v_hat_seq"], p=2, dim=-1, eps=1e-6) * math.sqrt(float(D_STATE))
            lg_op = t4_model.readout(vh_ren)
            lg_raw = t4_model.forward_kv_head(vh_ren, torch.tensor(sp.reset_mask, device=device), lg_op)
            lg_cal = mackay_pi8_logits(lg_raw.cpu().numpy(), tr_d["logit_var"].cpu().numpy())
            acc = nll_acc_from_logits(lg_cal, sp.targets, mask=sp.eval_mask)["acc"]
            em_t = torch.tensor(sp.eval_mask, device=device, dtype=torch.bool)
            er = _effective_rank(vh_ren[em_t])
            return {"acc": acc, "eff_rank": er}

        s4_raw_acc = nll_acc_from_logits(s4_te["logits_cal"], s4_te_sp.targets, mask=s4_te_sp.eval_mask)["acc"]
        s4_raw_er = _effective_rank(s4_te["v_hat_seq"][torch.tensor(s4_te_sp.eval_mask, device=device)])
        s4_ren = _renorm_eval(s4_te, s4_te_sp)

        s2_raw_acc = nll_acc_from_logits(s2_te["logits_cal"], s2_te_sp.targets, mask=s2_te_sp.eval_mask)["acc"]
        s2_raw_er = _effective_rank(s2_te["v_hat_seq"][torch.tensor(s2_te_sp.eval_mask, device=device)])
        s2_ren = _renorm_eval(s2_te, s2_te_sp)

    sphere_renorm_cmp = {
        "S4_raw_acc": s4_raw_acc,
        "S4_sphere_renorm_acc": s4_ren["acc"],
        "S4_raw_eff_rank": s4_raw_er,
        "S4_sphere_renorm_eff_rank": s4_ren["eff_rank"],
        "S2_raw_acc": s2_raw_acc,
        "S2_sphere_renorm_acc": s2_ren["acc"],
        "S2_raw_eff_rank": s2_raw_er,
        "S2_sphere_renorm_eff_rank": s2_ren["eff_rank"],
    }

    # 4. S2 Action-Blindness Breakdown (fit strictly on S2 train continuous transitions, eval strictly on S2 test!)
    def _s2_action_features(tr_d: dict[str, Any], sp: Any) -> dict[str, torch.Tensor]:
        vm = torch.tensor(sp.valid_mask[:, :-1] & sp.valid_mask[:, 1:] & (~sp.reset_mask[:, 1:]), device=device, dtype=torch.bool)
        vt = tr_d["v_seq"][:, :-1][vm]
        vtp1 = tr_d["v_seq"][:, 1:][vm]
        ut = tr_d["u_seq"][:, :-1][vm]
        mut = tr_d["mu_seq"][:, :-1][vm]
        at = torch.tensor(sp.actions[:, :-1], device=device, dtype=torch.long)[vm]
        kron = torch.einsum("ni,nj->nij", vt, vtp1).reshape(vt.shape[0], D_STATE * D_STATE)
        return {
            "u": ut,
            "lin_dv": torch.cat([vt, vtp1 - vt], dim=-1),
            "kron": kron,
            "kron_mu": torch.cat([kron, mut], dim=-1),
            "y": at,
        }

    f_tr = _s2_action_features(s2_tr, s2_tr_sp)
    f_te = _s2_action_features(s2_te, s2_te_sp)
    w_u = _fit_ridge_classifier(f_tr["u"], f_tr["y"], N_OPS, reg=1.0)
    w_dv = _fit_ridge_classifier(f_tr["lin_dv"], f_tr["y"], N_OPS, reg=1.0)
    w_kr = _fit_ridge_classifier(f_tr["kron"], f_tr["y"], N_OPS, reg=10.0)
    w_krmu = _fit_ridge_classifier(f_tr["kron_mu"], f_tr["y"], N_OPS, reg=10.0)

    action_blindness = {
        "probe_u_to_action_acc": _eval_ridge_acc(w_u, f_te["u"], f_te["y"]),
        "probe_linear_dv_action_acc": _eval_ridge_acc(w_dv, f_te["lin_dv"], f_te["y"]),
        "probe_kronecker_vv_action_acc": _eval_ridge_acc(w_kr, f_te["kron"], f_te["y"]),
        "probe_kronecker_plus_mu_action_acc": _eval_ridge_acc(w_krmu, f_te["kron_mu"], f_te["y"]),
        "Bayes_marginal_action_ceiling": _bayes_marginal_action_ceiling(s2_te_sp),
    }

    return {
        "s4_silent_step_curve": s4_curve,
        "s2_step_curve": s2_curve,
        "sphere_renorm_comparison": sphere_renorm_cmp,
        "s2_action_blindness": action_blindness,
    }
