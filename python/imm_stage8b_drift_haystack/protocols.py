"""Stage 8b diagnostic protocols:
1. Protocol 1: Non-Stationary Regime Flip (T=36, flip 2 latent traits at t=18).
2. Protocol 2: 160-Clause MDL Haystack (Novel Concept / Drift Detection over T_stream=160).
3. Protocol 3: <IT> Pronoun Coreference Router.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from imm_latent_physics_world.world import (
    ALL_COMBOS,
    ENTITY_SPECS,
    HELD_TEMPLATES,
    MOD_IDS,
    N_MODS,
    N_STATES,
    N_TRAITS,
    TRAIN_COMBOS,
    UNK_ENT,
    _render_clause,
    _sample_action_schedule,
    _step_transition,
)
from imm_stage4a_rls.model import (
    D_MU,
    D_SIGMA,
    AffineStableRLSModel,
    _slice_stats,
    _solve_ridge,
    auroc,
    fit_trait_probe_and_eval,
    get_device,
    infer_rls_episode_pair,
)
from imm_stage4d_sequential_rivals.model import infer_rls_bayescal_episode_pair
from imm_stage8b_drift_haystack.models import PosFreeGatedDeltaNetModel, PosFreeTTTLinearModel


# ---------------------------------------------------------------------------
# Pure-Python closed-form Chi-square CDF / inverse CDF (no scipy dependency)
# ---------------------------------------------------------------------------

def _gammaincc_upper(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) = Gamma(a, x) / Gamma(a)."""
    if x <= 0.0:
        return 1.0
    if x < a + 1.0:
        # Series for lower incomplete gamma P(a, x), return 1 - P(a, x)
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(500):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * 1e-14:
                break
        p_lower = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p_lower))
    # Lentz continued fraction for upper incomplete gamma Q(a, x)
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / max(b, fpmin)
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-14:
            break
    return max(0.0, min(1.0, math.exp(-x + a * math.log(x) - math.lgamma(a)) * h))


def chi2_sf(x: float, df: float) -> float:
    """Survival function P(Chi2_df > x)."""
    if x <= 0.0:
        return 1.0
    return _gammaincc_upper(0.5 * float(df), 0.5 * float(x))


def chi2_ppf(q: float, df: float) -> float:
    """Exact inverse CDF of Chi2_df at quantile q in (0, 1) via bisection."""
    if not (0.0 < q < 1.0):
        raise ValueError(f"q must be in (0, 1), got {q}")
    target_sf = 1.0 - float(q)
    lo = 0.0
    hi = max(float(df) * 4.0, 20.0)
    while chi2_sf(hi, df) > target_sf:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if chi2_sf(mid, df) > target_sf:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Validation Calibration for Mahalanobis Surprise & Fixed Forgetting
# ---------------------------------------------------------------------------

def _rls_trace_from_G(G: torch.Tensor, B_t: torch.Tensor, gamma: float) -> torch.Tensor:
    n, d_mu, _ = G.shape
    eye = torch.eye(d_mu, device=G.device, dtype=G.dtype).unsqueeze(0).expand(n, d_mu, d_mu)
    sigma_t = torch.linalg.solve(G + float(gamma) * eye, eye)
    b_sig = torch.bmm(B_t, sigma_t)
    return (b_sig * B_t).sum(dim=(-1, -2)).clamp_min(0.0)


@torch.no_grad()
def calibrate_mahalanobis_stats_on_val(
    model: AffineStableRLSModel,
    val_seen_x1: torch.Tensor,
    val_seen_x2: torch.Tensor,
    gamma: float,
) -> dict[str, Any]:
    """Calibrate readout-subspace Mahalanobis noise scale strictly on stationary val_seen p2."""
    _, b1, B1, o1, _, _ = model.affine_rollout(val_seen_x1)
    _, b2, B2, o2, _, _ = model.affine_rollout(val_seen_x2)

    n = val_seen_x1.shape[0]
    dev = val_seen_x1.device
    dtype = b1.dtype
    d_sub = int(N_STATES)  # 8-dim state-readout subspace
    eye_mu = torch.eye(D_MU, device=dev, dtype=dtype).unsqueeze(0).expand(n, D_MU, D_MU)
    eye_sub = torch.eye(d_sub, device=dev, dtype=dtype).unsqueeze(0)

    W_out = model.readout.weight.detach()  # [8, 32]
    Q_out, _ = torch.linalg.qr(W_out.T)  # [32, 8]
    P_out = Q_out.T  # [8, 32] orthonormal basis of state-readout subspace

    r1 = o1[:, 1:, :] - b1[:, :-1, :]
    r2 = o2[:, 1:, :] - b2[:, :-1, :]
    btB1 = torch.matmul(B1[:, :-1].transpose(-1, -2), B1[:, :-1])
    btr1 = torch.matmul(B1[:, :-1].transpose(-1, -2), r1.unsqueeze(-1)).squeeze(-1)
    btB2 = torch.matmul(B2[:, :-1].transpose(-1, -2), B2[:, :-1])
    btr2 = torch.matmul(B2[:, :-1].transpose(-1, -2), r2.unsqueeze(-1)).squeeze(-1)

    # Accumulate Para 1 to enter stationary regime in Para 2
    G = btB1.sum(dim=1)
    u = btr1.sum(dim=1)
    c8_list = []
    r8_list = []
    for j in range(5):
        m_prev = _solve_ridge(G, u, gamma)
        sigma_prev = torch.linalg.solve(G + float(gamma) * eye_mu, eye_mu)
        Bj = B2[:, j]
        ej = r2[:, j] - torch.bmm(Bj, m_prev.unsqueeze(-1)).squeeze(-1)
        ej8 = ej @ P_out.T
        Bj8 = torch.matmul(P_out.unsqueeze(0), Bj)
        C8 = eye_sub + torch.bmm(torch.bmm(Bj8, sigma_prev), Bj8.transpose(-1, -2))
        sol8 = torch.linalg.solve(C8, ej8.unsqueeze(-1)).squeeze(-1)
        c8_list.append((ej8 * sol8).sum(dim=-1))
        r8_list.append((ej8 * ej8).sum(dim=-1))
        G = G + btB2[:, j]
        u = u + btr2[:, j]

    c8_all = torch.cat(c8_list, dim=0)
    r8_all = torch.cat(r8_list, dim=0)
    sig2_8 = max(float(c8_all.mean().item() / float(d_sub)), 1e-6)
    raw_sig2_8 = max(float(r8_all.mean().item() / float(d_sub)), 1e-6)

    val_maha8 = (c8_all / sig2_8).cpu().numpy()
    raw_norm8 = (r8_all / raw_sig2_8).cpu().numpy()

    return {
        "d_sub": d_sub,
        "P_out": P_out,
        "sigma2_8": float(sig2_8),
        "raw_sigma2_8": float(raw_sig2_8),
        "val_maha_mean": float(np.mean(val_maha8)),
        "val_maha_std": float(np.std(val_maha8)),
        "val_maha_q95": float(np.quantile(val_maha8, 0.95)),
        "val_maha_max": float(np.max(val_maha8)),
        "naive_tau_q95": float(chi2_ppf(0.95, float(d_sub))),
        "naive_emp_q95": float(np.quantile(raw_norm8, 0.95)),
    }


# ---------------------------------------------------------------------------
# Protocol 1: Non-Stationary Regime Flip (T=36, flip 2 latent traits at t=18)
# ---------------------------------------------------------------------------

def _flip_two_traits(traits: tuple[int, int, int, int], rng: np.random.Generator) -> tuple[int, int, int, int]:
    idx = rng.choice(N_TRAITS, size=2, replace=False)
    out = list(traits)
    for k in idx:
        out[int(k)] = 1 - int(out[int(k)])
    return (out[0], out[1], out[2], out[3])


def generate_regime_flip_streams(
    specs: list[dict[str, Any]],
    streams_per_entity: int,
    seed: int,
    stream_salt: int,
    t_total: int = 36,
    t_flip: int = 18,
    templates: tuple[int, ...] = HELD_TEMPLATES,
) -> dict[str, Any]:
    """Generate T=36 continuous physics trajectories with 2 latent traits flipped at t=18."""
    rng = np.random.default_rng(int(seed) * 1000003 + int(stream_salt))
    n = len(specs) * int(streams_per_entity)
    tokens = np.zeros((n, t_total, 16), dtype=np.int64)
    targets = np.zeros((n, t_total), dtype=np.int64)
    states = np.zeros((n, t_total), dtype=np.int64)
    actions = np.zeros((n, t_total), dtype=np.int64)
    pre_traits = np.zeros((n, N_TRAITS), dtype=np.int64)
    post_traits = np.zeros((n, N_TRAITS), dtype=np.int64)

    idx = 0
    for spec in specs:
        ent_tok = int(spec["tok_id"])
        z_pre = tuple(int(x) for x in spec["traits"])
        for _ in range(int(streams_per_entity)):
            z_post = _flip_two_traits(z_pre, rng)
            s = int(rng.integers(0, N_STATES))
            # Build 6-step action schedules covering all 4 traits every 6 steps
            act_blocks = [_sample_action_schedule(rng) for _ in range((t_total + 5) // 6)]
            act_seq = np.concatenate(act_blocks, axis=0)[:t_total]
            for t in range(t_total):
                a = int(act_seq[t])
                z_cur = z_pre if t < t_flip else z_post
                tpl = int(templates[int(rng.integers(0, len(templates)))])
                m1 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
                m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
                states[idx, t] = s
                actions[idx, t] = a
                tokens[idx, t] = _render_clause(ent_tok, s, a, tpl, m1, m2)
                s_next = _step_transition(s, a, z_cur, True, rng)
                targets[idx, t] = s_next
                s = s_next
            pre_traits[idx] = np.asarray(z_pre, dtype=np.int64)
            post_traits[idx] = np.asarray(z_post, dtype=np.int64)
            idx += 1

    return {
        "tokens": tokens,
        "targets": targets,
        "states": states,
        "actions": actions,
        "pre_traits": pre_traits,
        "post_traits": post_traits,
        "t_flip": int(t_flip),
        "t_total": int(t_total),
    }


def _protocol1_slices(logits: np.ndarray, targets: np.ndarray, t_flip: int = 18) -> dict[str, dict[str, float]]:
    return {
        "pre_flip": _slice_stats(logits[:, :t_flip], targets[:, :t_flip]),
        "post_flip_all": _slice_stats(logits[:, t_flip:], targets[:, t_flip:]),
        "post_flip_immediate": _slice_stats(logits[:, t_flip : t_flip + 6], targets[:, t_flip : t_flip + 6]),
        "post_flip_settled": _slice_stats(logits[:, t_flip + 6 :], targets[:, t_flip + 6 :]),
        "all": _slice_stats(logits, targets),
    }


@torch.no_grad()
def infer_rls_regime_rollout(
    model: AffineStableRLSModel,
    seq_gpu: torch.Tensor,
    gamma: float,
    kappa: float,
    regime: str,
    fixed_forget: float = 0.85,
    maha_stats: dict[str, Any] | None = None,
    surprise_tau: float = 28.0,
    surprise_ce_tau: float = 9.5,
    surprise_gamma_min: float = 0.0,
) -> dict[str, Any]:
    """Closed-form RLS rollout over T steps for Static / FixedForget / SurpriseForget."""
    _, b_seq, B_seq, o_seq, _, _ = model.affine_rollout(seq_gpu)
    n, t_len, _ = b_seq.shape
    dev = seq_gpu.device
    dtype = b_seq.dtype

    r_seq = o_seq[:, 1:, :] - b_seq[:, :-1, :]  # [N, T-1, D_SIGMA]
    btB = torch.matmul(B_seq[:, :-1].transpose(-1, -2), B_seq[:, :-1])  # [N, T-1, D_MU, D_MU]
    btr = torch.matmul(B_seq[:, :-1].transpose(-1, -2), r_seq.unsqueeze(-1)).squeeze(-1)  # [N, T-1, D_MU]

    eye_mu = torch.eye(D_MU, device=dev, dtype=dtype).unsqueeze(0).expand(n, D_MU, D_MU)
    d_sub = int(N_STATES)
    eye_sub = torch.eye(d_sub, device=dev, dtype=dtype).unsqueeze(0)
    if maha_stats is not None:
        P_out = maha_stats["P_out"].to(device=dev, dtype=dtype)
        sig2_8 = float(maha_stats["sigma2_8"])
    else:
        W_out = model.readout.weight.detach()
        Q_out, _ = torch.linalg.qr(W_out.T)
        P_out = Q_out.T
        sig2_8 = 1.0

    G = torch.zeros(n, D_MU, D_MU, device=dev, dtype=dtype)
    u = torch.zeros(n, D_MU, device=dev, dtype=dtype)

    logits_pt = []
    logits_bc = []
    surprise_scores = []
    forget_triggers = []

    for t in range(t_len):
        if t == 0:
            m_t = torch.zeros(n, D_MU, device=dev, dtype=dtype)
        else:
            j = t - 1
            if regime == "static":
                lam = torch.ones((n,), device=dev, dtype=dtype)
            elif regime == "fixed_forget":
                lam = torch.full((n,), float(fixed_forget), device=dev, dtype=dtype)
            elif regime == "surprise_forget":
                # Predictive readout-subspace Mahalanobis + E_obs BayesCal surprise BEFORE absorbing j
                m_prev = _solve_ridge(G, u, gamma)
                sigma_prev = torch.linalg.solve(G + float(gamma) * eye_mu, eye_mu)
                Bj = B_seq[:, j]
                ej = r_seq[:, j] - torch.bmm(Bj, m_prev.unsqueeze(-1)).squeeze(-1)
                ej8 = ej @ P_out.T
                Bj8 = torch.matmul(P_out.unsqueeze(0), Bj)
                S_j = sig2_8 * (eye_sub + torch.bmm(torch.bmm(Bj8, sigma_prev), Bj8.transpose(-1, -2)))
                sol8 = torch.linalg.solve(S_j, ej8.unsqueeze(-1)).squeeze(-1)
                maha_j = (ej8 * sol8).sum(dim=-1)

                tr_j = _rls_trace_from_G(G, Bj, gamma)
                temp_j = torch.sqrt(1.0 + float(kappa) * tr_j / float(D_SIGMA)).unsqueeze(-1)
                lg_j = model.readout(b_seq[:, j] + torch.bmm(Bj, m_prev.unsqueeze(-1)).squeeze(-1)) / temp_j
                s_obs_j = model.readout(o_seq[:, j + 1]).argmax(dim=-1)
                ce_j = torch.nn.functional.cross_entropy(lg_j, s_obs_j, reduction="none")

                trig = ((maha_j > float(surprise_tau)) | (ce_j > float(surprise_ce_tau))) & (t >= 3)
                lam = torch.where(
                    trig,
                    torch.full((n,), float(surprise_gamma_min), device=dev, dtype=dtype),
                    torch.ones((n,), device=dev, dtype=dtype),
                )
                surprise_scores.append(torch.maximum(maha_j / float(surprise_tau), ce_j / float(surprise_ce_tau)).cpu().numpy())
                forget_triggers.append(trig.cpu().numpy())
            else:
                raise ValueError(f"Unknown RLS regime: {regime}")

            G = lam.view(n, 1, 1) * G + btB[:, j]
            u = lam.view(n, 1) * u + btr[:, j]
            m_t = _solve_ridge(G, u, gamma)

        z_t = b_seq[:, t] + torch.bmm(B_seq[:, t], m_t.unsqueeze(-1)).squeeze(-1)
        lg_t = model.readout(z_t)
        tr_t = _rls_trace_from_G(G, B_seq[:, t], gamma)
        temp_t = torch.sqrt(1.0 + float(kappa) * tr_t / float(D_SIGMA)).unsqueeze(-1)
        logits_pt.append(lg_t)
        logits_bc.append(lg_t / temp_t)

    out: dict[str, Any] = {
        "logits_point": torch.stack(logits_pt, dim=1).cpu().numpy(),
        "logits_bayescal": torch.stack(logits_bc, dim=1).cpu().numpy(),
    }
    if surprise_scores:
        out["surprise_scores"] = np.stack(surprise_scores, axis=1)
        out["forget_triggers"] = np.stack(forget_triggers, axis=1)
    return out


def calibrate_protocol1_hyperparams(
    model: AffineStableRLSModel,
    seed: int,
    gamma: float,
    kappa: float,
    maha_stats: dict[str, Any],
    fixed_forget_grid: list[float],
    surprise_fwer_alpha: float = 0.05,
    surprise_gamma_min: float = 0.0,
) -> dict[str, Any]:
    """Tune FixedForget gamma and compute closed-form Bonferroni SurpriseForget thresholds strictly on Val-Seen."""
    dev = get_device()
    val_flip = generate_regime_flip_streams(
        specs=ENTITY_SPECS["val_seen"],
        streams_per_entity=8,
        seed=seed,
        stream_salt=777001,
        t_total=36,
        t_flip=18,
        templates=HELD_TEMPLATES,
    )
    x_val = torch.tensor(val_flip["tokens"], dtype=torch.long, device=dev)
    y_val = val_flip["targets"]

    best_ff = float(fixed_forget_grid[0])
    best_score = -1e9
    ff_curve = []
    for ff in fixed_forget_grid:
        out = infer_rls_regime_rollout(model, x_val, gamma=gamma, kappa=kappa, regime="fixed_forget", fixed_forget=float(ff))
        sl = _protocol1_slices(out["logits_bayescal"], y_val, t_flip=18)
        acc_bal = 0.5 * (sl["pre_flip"]["acc"] + sl["post_flip_all"]["acc"])
        nll_bal = 0.5 * (sl["pre_flip"]["nll"] + sl["post_flip_all"]["nll"])
        ff_curve.append({"fixed_forget": float(ff), "acc_bal": acc_bal, "nll_bal": nll_bal})
        if acc_bal > best_score + 1e-9:
            best_score = acc_bal
            best_ff = float(ff)

    # Closed-form Bonferroni union-bound thresholds over T=36 steps (alpha/2 for Maha_8 + alpha/2 for E_obs MDL)
    half_alpha = 0.5 * float(surprise_fwer_alpha)
    tau_maha = chi2_ppf(1.0 - half_alpha / 36.0, float(N_STATES))
    tau_ce = math.log(float(N_STATES) * 36.0 / half_alpha)

    return {
        "best_fixed_forget": best_ff,
        "fixed_forget_curve": ff_curve,
        "surprise_tau": float(tau_maha),
        "surprise_ce_tau": float(tau_ce),
        "surprise_gamma_min": float(surprise_gamma_min),
    }


@torch.no_grad()
def eval_protocol1(
    dn_model: PosFreeGatedDeltaNetModel,
    ttt_model: PosFreeTTTLinearModel,
    rls_model: AffineStableRLSModel,
    seed: int,
    gamma: float,
    kappa: float,
    maha_stats: dict[str, Any],
    p1_cal: dict[str, Any],
) -> dict[str, Any]:
    """Run Protocol 1 (T=36 regime flip at t=18) across all 5 arms on Seen and Unseen."""
    dev = get_device()
    seen_data = generate_regime_flip_streams(
        specs=ENTITY_SPECS["train"],
        streams_per_entity=4,
        seed=seed,
        stream_salt=881001,
    )
    unseen_data = generate_regime_flip_streams(
        specs=ENTITY_SPECS["held_seen"],
        streams_per_entity=16,
        seed=seed,
        stream_salt=881002,
    )

    dn_model.eval()
    ttt_model.eval()
    rls_model.eval()

    results: dict[str, Any] = {}
    max_t36_peek = 0.0

    for sp_name, sp_data, mask_seq in (
        ("seen", seen_data, False),
        ("unseen", unseen_data, True),
    ):
        x_raw = torch.tensor(sp_data["tokens"], dtype=torch.long, device=dev)
        x_seq = x_raw.clone()
        if mask_seq:
            x_seq[x_seq >= 54] = UNK_ENT
        y_tgt = sp_data["targets"]

        dn_logits = dn_model.forward_clauses(x_seq).cpu().numpy()
        ttt_logits = ttt_model.forward_clauses(x_seq).cpu().numpy()

        # Future-peek check at t=18 across T=36
        x_pert = x_seq[:16].clone()
        x_pert[:, 18, :] = UNK_ENT
        max_t36_peek = max(
            max_t36_peek,
            float((dn_model.forward_clauses(x_seq[:16])[:, :18] - dn_model.forward_clauses(x_pert)[:, :18]).abs().max().item()),
            float((ttt_model.forward_clauses(x_seq[:16])[:, :18] - ttt_model.forward_clauses(x_pert)[:, :18]).abs().max().item()),
        )

        rls_static = infer_rls_regime_rollout(
            rls_model, x_raw, gamma=gamma, kappa=kappa, regime="static"
        )
        rls_fixed = infer_rls_regime_rollout(
            rls_model,
            x_raw,
            gamma=gamma,
            kappa=kappa,
            regime="fixed_forget",
            fixed_forget=float(p1_cal["best_fixed_forget"]),
        )
        rls_surp = infer_rls_regime_rollout(
            rls_model,
            x_raw,
            gamma=gamma,
            kappa=kappa,
            regime="surprise_forget",
            maha_stats=maha_stats,
            surprise_tau=float(p1_cal["surprise_tau"]),
            surprise_ce_tau=float(p1_cal["surprise_ce_tau"]),
            surprise_gamma_min=float(p1_cal["surprise_gamma_min"]),
        )

        # Future-peek check for SurpriseForget at t=18
        x_raw_pert = x_raw[:16].clone()
        x_raw_pert[:, 18, :] = UNK_ENT
        surp_ref = infer_rls_regime_rollout(
            rls_model, x_raw[:16], gamma=gamma, kappa=kappa, regime="surprise_forget",
            maha_stats=maha_stats, surprise_tau=float(p1_cal["surprise_tau"]),
            surprise_ce_tau=float(p1_cal["surprise_ce_tau"]),
            surprise_gamma_min=float(p1_cal["surprise_gamma_min"]),
        )
        surp_pert = infer_rls_regime_rollout(
            rls_model, x_raw_pert, gamma=gamma, kappa=kappa, regime="surprise_forget",
            maha_stats=maha_stats, surprise_tau=float(p1_cal["surprise_tau"]),
            surprise_ce_tau=float(p1_cal["surprise_ce_tau"]),
            surprise_gamma_min=float(p1_cal["surprise_gamma_min"]),
        )
        max_t36_peek = max(
            max_t36_peek,
            float(np.max(np.abs(surp_ref["logits_bayescal"][:, :18] - surp_pert["logits_bayescal"][:, :18]))),
        )

        trigs = rls_surp["forget_triggers"]  # [N, 35], index j=t-1 corresponds to transition t-1 -> t
        pre_trig_rate = float(trigs[:, :17].any(axis=1).mean())
        post_trig_rate = float(trigs[:, 17:].any(axis=1).mean())

        results[sp_name] = {
            "gated_deltanet": _protocol1_slices(dn_logits, y_tgt, t_flip=18),
            "ttt_linear": _protocol1_slices(ttt_logits, y_tgt, t_flip=18),
            "rls_static": _protocol1_slices(rls_static["logits_bayescal"], y_tgt, t_flip=18),
            "rls_fixed_forget": _protocol1_slices(rls_fixed["logits_bayescal"], y_tgt, t_flip=18),
            "rls_surprise_forget": _protocol1_slices(rls_surp["logits_bayescal"], y_tgt, t_flip=18),
            "surprise_diagnostics": {
                "pre_flip_any_trigger_rate": pre_trig_rate,
                "post_flip_any_trigger_rate": post_trig_rate,
                "mean_triggers_pre": float(trigs[:, :17].sum(axis=1).mean()),
                "mean_triggers_post": float(trigs[:, 17:].sum(axis=1).mean()),
            },
        }

    results["future_peek_t36_max"] = float(max_t36_peek)
    results["calibration"] = p1_cal
    return results


# ---------------------------------------------------------------------------
# Protocol 2: 160-Clause MDL Haystack (Novel Concept / Drift Detection)
# ---------------------------------------------------------------------------

def generate_haystack_streams(
    seed: int,
    t_stream: int = 160,
    needle_len: int = 8,
    n_clean_streams: int = 32,
    n_needle_streams: int = 32,
) -> dict[str, Any]:
    """Generate 64 Unseen 160-clause streams (32 pure-clean, 32 with injected novel-concept needle) + clean follow-up."""
    rng = np.random.default_rng(int(seed) * 1000003 + 882001)
    specs = ENTITY_SPECS["held_seen"]
    n_tot = int(n_clean_streams) + int(n_needle_streams)

    tokens = np.zeros((n_tot, t_stream, 16), dtype=np.int64)
    targets = np.zeros((n_tot, t_stream), dtype=np.int64)
    anom_labels = np.zeros((n_tot, t_stream - 1), dtype=np.int64)  # transition j = t-1 -> t
    is_needle_stream = np.zeros((n_tot,), dtype=bool)
    base_traits = np.zeros((n_tot, N_TRAITS), dtype=np.int64)
    base_ent_ids = np.zeros((n_tot,), dtype=np.int64)
    followup_tokens = np.zeros((n_tot, 6, 16), dtype=np.int64)
    followup_targets = np.zeros((n_tot, 6), dtype=np.int64)

    for idx in range(n_tot):
        spec = specs[idx % len(specs)]
        ent_tok = int(spec["tok_id"])
        z_base = tuple(int(x) for x in spec["traits"])
        has_needle = idx >= int(n_clean_streams)
        is_needle_stream[idx] = has_needle
        base_traits[idx] = np.asarray(z_base, dtype=np.int64)
        base_ent_ids[idx] = int(spec["local_idx"])

        # Choose a distinct novel/drift concept with >= 2 traits flipped from z_base
        cands = [c for c in ALL_COMBOS if sum(a != b for a, b in zip(c, z_base)) >= 2]
        z_needle = cands[int(rng.integers(0, len(cands)))]
        t_start = int(rng.integers(24, t_stream - needle_len - 16)) if has_needle else -1

        s = int(rng.integers(0, N_STATES))
        act_blocks = [_sample_action_schedule(rng) for _ in range((t_stream + 5) // 6)]
        act_seq = np.concatenate(act_blocks, axis=0)[:t_stream]

        for t in range(t_stream):
            a = int(act_seq[t])
            in_needle = has_needle and (t_start <= t < t_start + needle_len)
            z_cur = z_needle if in_needle else z_base
            tpl = int(HELD_TEMPLATES[int(rng.integers(0, len(HELD_TEMPLATES)))])
            m1 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
            m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
            tokens[idx, t] = _render_clause(ent_tok, s, a, tpl, m1, m2)
            s_next = _step_transition(s, a, z_cur, True, rng)
            targets[idx, t] = s_next
            if t > 0:
                prev_in_needle = has_needle and (t_start <= t - 1 < t_start + needle_len)
                # Transition j = t-1 -> t is anomalous iff step t-1 was governed by needle concept
                anom_labels[idx, t - 1] = 1 if prev_in_needle else 0
            s = s_next

        # Clean 6-clause follow-up on z_base to test clean entity recovery
        s_fu = int(rng.integers(0, N_STATES))
        act_fu = _sample_action_schedule(rng)
        for t in range(6):
            a = int(act_fu[t])
            tpl = int(HELD_TEMPLATES[int(rng.integers(0, len(HELD_TEMPLATES)))])
            m1 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
            m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
            followup_tokens[idx, t] = _render_clause(ent_tok, s_fu, a, tpl, m1, m2)
            s_next = _step_transition(s_fu, a, z_base, True, rng)
            followup_targets[idx, t] = s_next
            s_fu = s_next

    return {
        "tokens": tokens,
        "targets": targets,
        "anom_labels": anom_labels,  # [N, 159]
        "is_needle_stream": is_needle_stream,
        "base_traits": base_traits,
        "base_ent_ids": base_ent_ids,
        "followup_tokens": followup_tokens,
        "followup_targets": followup_targets,
    }


def _detection_metrics(
    scores: np.ndarray,  # [N, M]
    alerts: np.ndarray,  # [N, M] bool
    labels: np.ndarray,  # [N, M] 0/1
    is_needle_stream: np.ndarray,  # [N] bool
    t_stream: int = 160,
) -> dict[str, Any]:
    pred = alerts.astype(bool)
    pos = labels == 1
    neg = labels == 0

    tp = int((pred & pos).sum())
    fp = int((pred & neg).sum())
    fn = int((~pred & pos).sum())
    prec = float(tp / max(tp + fp, 1))
    rec = float(tp / max(tp + fn, 1))
    f1 = float(2.0 * prec * rec / max(prec + rec, 1e-12)) if (prec + rec) > 0.0 else 0.0

    # False alarms per 160 clauses measured on pure-clean streams (and overall clean transitions scaled to 160)
    clean_streams = ~is_needle_stream
    fa_per_clean_stream = float(pred[clean_streams].sum(axis=1).mean())
    n_eval_steps = pred.shape[1]
    fa_per_160_clean_scaled = float(fa_per_clean_stream * (float(t_stream) / float(n_eval_steps)))
    clean_unfragmented = float((pred[clean_streams].sum(axis=1) == 0).mean())

    auc = auroc(scores.reshape(-1), labels.reshape(-1))
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auroc": auc,
        "false_alarms_per_clean_stream": fa_per_clean_stream,
        "false_alarms_per_160": fa_per_160_clean_scaled,
        "clean_stream_unfragmented_rate": clean_unfragmented,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


@torch.no_grad()
def eval_protocol2(
    rls_model: AffineStableRLSModel,
    tr_p1_x: torch.Tensor,
    tr_p2_x: torch.Tensor,
    tr_p1_y: torch.Tensor,
    tr_p2_y: torch.Tensor,
    train_traits: np.ndarray,
    seed: int,
    gamma: float,
    kappa: float,
    maha_stats: dict[str, Any],
    haystack_fwer_alpha: float = 0.05,
    t_stream: int = 160,
    needle_len: int = 8,
) -> dict[str, Any]:
    """Compare Naive-Stage4a-Manager vs Bonferroni-Mahalanobis-Manager over T_stream=160."""
    rls_model.eval()
    dev = get_device()

    # Fit linear trait probe ONLY on train_entity_bank & M_train (identical to Stage 4a)
    m_train = rls_model.train_entity_bank.weight.detach().cpu().numpy()

    hay = generate_haystack_streams(seed=seed, t_stream=t_stream, needle_len=needle_len)
    x_hay = torch.tensor(hay["tokens"], dtype=torch.long, device=dev)
    x_fu = torch.tensor(hay["followup_tokens"], dtype=torch.long, device=dev)
    y_fu = hay["followup_targets"]
    labels_all = hay["anom_labels"]  # [N, 159]
    burn_in = 6  # steps 0..5 initialize clean entity bank; evaluate detections on j >= 5 (t = 6..159, 154 tests)

    _, b_hay, B_hay, o_hay, _, _ = rls_model.affine_rollout(x_hay)
    _, b_fu, B_fu, _, _, _ = rls_model.affine_rollout(x_fu)

    n = x_hay.shape[0]
    dtype = b_hay.dtype
    eye_mu = torch.eye(D_MU, device=dev, dtype=dtype).unsqueeze(0).expand(n, D_MU, D_MU)
    d_sub = int(N_STATES)
    eye_sub = torch.eye(d_sub, device=dev, dtype=dtype).unsqueeze(0)
    P_out = maha_stats["P_out"].to(device=dev, dtype=dtype)
    sig2_8 = float(maha_stats["sigma2_8"])
    raw_sig2_8 = float(maha_stats["raw_sigma2_8"])

    r_hay = o_hay[:, 1:, :] - b_hay[:, :-1, :]  # [N, 159, D_SIGMA]
    btB = torch.matmul(B_hay[:, :-1].transpose(-1, -2), B_hay[:, :-1])
    btr = torch.matmul(B_hay[:, :-1].transpose(-1, -2), r_hay.unsqueeze(-1)).squeeze(-1)

    # Naive unadjusted alpha=0.05 threshold vs closed-form Bonferroni alpha/160 threshold
    tau_naive = float(maha_stats["naive_tau_q95"])
    half_alpha_step = 0.5 * float(haystack_fwer_alpha) / float(t_stream)
    tau_bonf_maha = chi2_ppf(1.0 - half_alpha_step, float(d_sub))
    tau_bonf_ce = math.log(float(N_STATES) / half_alpha_step)

    def _run_manager(mode: str) -> dict[str, Any]:
        G = torch.zeros(n, D_MU, D_MU, device=dev, dtype=dtype)
        u = torch.zeros(n, D_MU, device=dev, dtype=dtype)
        scores_list = []
        alerts_list = []
        clean_kept = []

        for j in range(t_stream - 1):
            if j < burn_in:
                G = G + btB[:, j]
                u = u + btr[:, j]
                continue

            m_prev = _solve_ridge(G, u, gamma)
            Bj = B_hay[:, j]
            ej = r_hay[:, j] - torch.bmm(Bj, m_prev.unsqueeze(-1)).squeeze(-1)
            ej8 = ej @ P_out.T

            if mode == "naive":
                # Unscaled isotropic residual norm (no Sigma_t covariance scaling, no Bonferroni)
                sc = (ej8 * ej8).sum(dim=-1) / raw_sig2_8
                alert = sc > tau_naive
            elif mode == "bonferroni_maha":
                # Exact covariance-scaled Mahalanobis + E_obs MDL excess with Bonferroni 1/160 bound
                sigma_prev = torch.linalg.solve(G + float(gamma) * eye_mu, eye_mu)
                Bj8 = torch.matmul(P_out.unsqueeze(0), Bj)
                S_j = sig2_8 * (eye_sub + torch.bmm(torch.bmm(Bj8, sigma_prev), Bj8.transpose(-1, -2)))
                sol8 = torch.linalg.solve(S_j, ej8.unsqueeze(-1)).squeeze(-1)
                maha_j = (ej8 * sol8).sum(dim=-1)

                tr_j = _rls_trace_from_G(G, Bj, gamma)
                temp_j = torch.sqrt(1.0 + float(kappa) * tr_j / float(D_SIGMA)).unsqueeze(-1)
                lg_j = rls_model.readout(b_hay[:, j] + torch.bmm(Bj, m_prev.unsqueeze(-1)).squeeze(-1)) / temp_j
                s_obs_j = rls_model.readout(o_hay[:, j + 1]).argmax(dim=-1)
                ce_j = torch.nn.functional.cross_entropy(lg_j, s_obs_j, reduction="none")

                sc = torch.maximum(maha_j / tau_bonf_maha, ce_j / tau_bonf_ce)
                alert = (maha_j > tau_bonf_maha) | (ce_j > tau_bonf_ce)
            else:
                raise ValueError(mode)

            scores_list.append(sc.cpu().numpy())
            alerts_list.append(alert.cpu().numpy())

            # Symmetric quarantine update rule for both managers: exclude anomalous transitions
            keep = (~alert).to(dtype=dtype)
            clean_kept.append(keep.cpu().numpy())
            G = G + keep.view(n, 1, 1) * btB[:, j]
            u = u + keep.view(n, 1) * btr[:, j]

        scores_np = np.stack(scores_list, axis=1)  # [N, 153]
        alerts_np = np.stack(alerts_list, axis=1)  # [N, 153]
        labels_eval = labels_all[:, burn_in:]  # [N, 153]
        det = _detection_metrics(scores_np, alerts_np, labels_eval, hay["is_needle_stream"], t_stream=t_stream)

        # Clean entity recovery on follow-up 6-clause paragraph of z_base
        m_clean = _solve_ridge(G, u, gamma)
        z_fu = b_fu + torch.einsum("btdm,bm->btd", B_fu, m_clean)
        lg_fu = rls_model.readout(z_fu)
        # BayesCal temperature using clean G
        tr_list = [_rls_trace_from_G(G, B_fu[:, t], gamma) for t in range(6)]
        tr_fu = torch.stack(tr_list, dim=1)
        temp_fu = torch.sqrt(1.0 + float(kappa) * tr_fu / float(D_SIGMA)).unsqueeze(-1)
        lg_fu_bc = (lg_fu / temp_fu).cpu().numpy()

        fu_all = _slice_stats(lg_fu_bc, y_fu)
        fu_clean = _slice_stats(lg_fu_bc[~hay["is_needle_stream"]], y_fu[~hay["is_needle_stream"]])
        fu_needle = _slice_stats(lg_fu_bc[hay["is_needle_stream"]], y_fu[hay["is_needle_stream"]])

        # Trait probe on recovered m_clean
        probe = fit_trait_probe_and_eval(
            m_train=m_train,
            train_traits=train_traits,
            eval_m_by_split={
                "all": (m_clean.cpu().numpy(), hay["base_ent_ids"], hay["base_traits"]),
            },
        )
        kept_arr = np.stack(clean_kept, axis=1)
        clean_retention = float(kept_arr[labels_eval == 0].mean())

        return {
            "detection": det,
            "clean_entity_recovery": {
                "clean_followup_all": fu_all,
                "clean_followup_pure_streams": fu_clean,
                "clean_followup_needle_streams": fu_needle,
                "clean_transition_retention": clean_retention,
                "trait_episode_bit_acc": probe["all"]["episode_bit_acc"],
                "trait_episode_combo_acc": probe["all"]["episode_combo_acc"],
            },
        }

    return {
        "thresholds": {
            "tau_naive_unadjusted": tau_naive,
            "tau_bonferroni_maha": tau_bonf_maha,
            "tau_bonferroni_ce": tau_bonf_ce,
            "alpha_bonferroni_step": 2.0 * half_alpha_step,
        },
        "naive_stage4a_manager": _run_manager("naive"),
        "bonferroni_mahalanobis_manager": _run_manager("bonferroni_maha"),
    }


# ---------------------------------------------------------------------------
# Protocol 3: <IT> Pronoun Coreference Router
# ---------------------------------------------------------------------------

def generate_it_router_streams(seed: int, n_episodes: int = 128) -> dict[str, Any]:
    """Generate T=32 streams: Seg1(A,6) + Seg2(B,6) + Seg3(Distractor,2) + Seg4(<IT>,6) + Seg5(DistFU,6) + Seg6(RefFU,6)."""
    rng = np.random.default_rng(int(seed) * 1000003 + 883001)
    specs = ENTITY_SPECS["held_seen"]
    t_total = 32
    tokens = np.zeros((n_episodes, t_total, 16), dtype=np.int64)
    targets = np.zeros((n_episodes, t_total), dtype=np.int64)
    slot_gt = np.zeros((n_episodes, t_total), dtype=np.int64)  # 0=A, 1=B
    seg_is_explicit = np.ones((n_episodes, t_total), dtype=bool)
    seg_starts = (0, 6, 12, 14, 20, 26)
    true_it_referent = np.zeros((n_episodes,), dtype=np.int64)  # 0=A, 1=B
    distractor_slot = np.zeros((n_episodes,), dtype=np.int64)  # 1=B, 0=A
    ent_a_tok = np.zeros((n_episodes,), dtype=np.int64)
    ent_b_tok = np.zeros((n_episodes,), dtype=np.int64)

    for idx in range(n_episodes):
        # Pick two Held-Seen entities with >= 2 differing traits so their physics are distinguishable
        while True:
            ia, ib = rng.choice(len(specs), size=2, replace=False)
            za = tuple(int(x) for x in specs[int(ia)]["traits"])
            zb = tuple(int(x) for x in specs[int(ib)]["traits"])
            if sum(x != y for x, y in zip(za, zb)) >= 2:
                break
        tok_a = int(specs[int(ia)]["tok_id"])
        tok_b = int(specs[int(ib)]["tok_id"])
        ent_a_tok[idx] = tok_a
        ent_b_tok[idx] = tok_b

        # Half of episodes: distractor is B, <IT> refers to A; other half: distractor is A, <IT> refers to B
        it_ref = idx % 2  # 0 => A, 1 => B
        dist = 1 - it_ref
        true_it_referent[idx] = it_ref
        distractor_slot[idx] = dist

        segs = [
            (0, 6, 0, True),        # Seg 1: Explicit A
            (6, 12, 1, True),       # Seg 2: Explicit B
            (12, 14, dist, True),   # Seg 3: Distractor switch (2 clauses)
            (14, 20, it_ref, False),  # Seg 4: <IT> anaphora (6 clauses, UNK_ENT token)
            (20, 26, dist, True),   # Seg 5: Explicit Distractor follow-up (6 clauses)
            (26, 32, it_ref, True), # Seg 6: Explicit Referent follow-up (6 clauses)
        ]

        for t0, t1, sl, explicit in segs:
            slen = t1 - t0
            z_cur = za if sl == 0 else zb
            tok_cur = (tok_a if sl == 0 else tok_b) if explicit else UNK_ENT
            s = int(rng.integers(0, N_STATES))
            acts = _sample_action_schedule(rng)[:slen]
            for dt in range(slen):
                t = t0 + dt
                a = int(acts[dt])
                tpl = int(HELD_TEMPLATES[int(rng.integers(0, len(HELD_TEMPLATES)))])
                m1 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
                m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
                tokens[idx, t] = _render_clause(tok_cur, s, a, tpl, m1, m2)
                s_next = _step_transition(s, a, z_cur, True, rng)
                targets[idx, t] = s_next
                slot_gt[idx, t] = sl
                seg_is_explicit[idx, t] = explicit
                s = s_next

    return {
        "tokens": tokens,
        "targets": targets,
        "slot_gt": slot_gt,
        "seg_is_explicit": seg_is_explicit,
        "seg_starts": seg_starts,
        "true_it_referent": true_it_referent,
        "distractor_slot": distractor_slot,
        "ent_a_tok": ent_a_tok,
        "ent_b_tok": ent_b_tok,
    }


def _protocol3_slices(logits: np.ndarray, targets: np.ndarray) -> dict[str, dict[str, float]]:
    return {
        "intro_ab": _slice_stats(logits[:, :12], targets[:, :12]),
        "it_t1_5": _slice_stats(logits[:, 15:20], targets[:, 15:20]),
        "it_all": _slice_stats(logits[:, 14:20], targets[:, 14:20]),
        "distractor_t0": _slice_stats(logits[:, 20], targets[:, 20]),
        "distractor_all": _slice_stats(logits[:, 20:26], targets[:, 20:26]),
        "referent_t0": _slice_stats(logits[:, 26], targets[:, 26]),
        "referent_all": _slice_stats(logits[:, 26:32], targets[:, 26:32]),
        "post_intro_all": _slice_stats(logits[:, 14:32], targets[:, 14:32]),
        "all": _slice_stats(logits, targets),
    }


@torch.no_grad()
def _eval_rls_it_router_mode(
    model: AffineStableRLSModel,
    x_raw: torch.Tensor,
    data: dict[str, Any],
    gamma: float,
    kappa: float,
    maha_stats: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    """Run causal multi-entity RLS rollout over Seg1..Seg6 for NoRouter / RecencyHeuristic / E_obs-Router."""
    _, b_seq, B_seq, o_seq, _, _ = model.affine_rollout(x_raw)
    n, t_len, _ = b_seq.shape
    dev = x_raw.device
    dtype = b_seq.dtype
    eye_mu = torch.eye(D_MU, device=dev, dtype=dtype).unsqueeze(0).expand(n, D_MU, D_MU)
    d_sub = int(N_STATES)
    eye_sub = torch.eye(d_sub, device=dev, dtype=dtype).unsqueeze(0)
    P_out = maha_stats["P_out"].to(device=dev, dtype=dtype)
    sig2_8 = float(maha_stats["sigma2_8"])

    # Two entity slots (0=A, 1=B); NoRouter ties both to slot 0
    G = torch.zeros(n, 2, D_MU, D_MU, device=dev, dtype=dtype)
    u = torch.zeros(n, 2, D_MU, device=dev, dtype=dtype)

    seg_starts = set(data["seg_starts"])  # {0, 6, 12, 14, 20, 26}
    it_ref_gt = torch.tensor(data["true_it_referent"], dtype=torch.long, device=dev)
    dist_slot = torch.tensor(data["distractor_slot"], dtype=torch.long, device=dev)

    # Known segment entity slots for explicit segments; <IT> segment (14..19) is ambiguous
    explicit_slot = torch.tensor(data["slot_gt"], dtype=torch.long, device=dev)
    is_explicit = torch.tensor(data["seg_is_explicit"], dtype=torch.bool, device=dev)

    logits_bc = []
    it_route_preds_t19 = None
    it_route_preds_per_step = []

    # Temporary buffer for E_obs-<IT>-Router during Seg 4 (t=14..19)
    G_it = torch.zeros(n, D_MU, D_MU, device=dev, dtype=dtype)
    u_it = torch.zeros(n, D_MU, device=dev, dtype=dtype)
    loglik_it = torch.zeros(n, 2, device=dev, dtype=dtype)

    for t in range(t_len):
        in_it_seg = 14 <= t < 20
        # Transition update ONLY within the same segment (never across segment boundary!)
        if t > 0 and (t not in seg_starts):
            r_prev = o_seq[:, t, :] - b_seq[:, t - 1, :]
            B_prev = B_seq[:, t - 1]
            btB_prev = torch.bmm(B_prev.transpose(-1, -2), B_prev)
            btr_prev = torch.bmm(B_prev.transpose(-1, -2), r_prev.unsqueeze(-1)).squeeze(-1)

            if mode == "no_router":
                G[:, 0] = G[:, 0] + btB_prev
                u[:, 0] = u[:, 0] + btr_prev
            elif mode == "recency":
                sl = explicit_slot[:, t - 1] if is_explicit[0, t - 1] else dist_slot
                idx_g = sl.view(n, 1, 1, 1).expand(-1, 1, D_MU, D_MU)
                idx_u = sl.view(n, 1, 1).expand(-1, 1, D_MU)
                cur_g = G.gather(1, idx_g).squeeze(1) + btB_prev
                cur_u = u.gather(1, idx_u).squeeze(1) + btr_prev
                G.scatter_(1, idx_g, cur_g.unsqueeze(1))
                u.scatter_(1, idx_u, cur_u.unsqueeze(1))
            elif mode == "e_obs_router":
                if not in_it_seg:
                    sl = explicit_slot[:, t - 1]
                    idx_g = sl.view(n, 1, 1, 1).expand(-1, 1, D_MU, D_MU)
                    idx_u = sl.view(n, 1, 1).expand(-1, 1, D_MU)
                    cur_g = G.gather(1, idx_g).squeeze(1) + btB_prev
                    cur_u = u.gather(1, idx_u).squeeze(1) + btr_prev
                    G.scatter_(1, idx_g, cur_g.unsqueeze(1))
                    u.scatter_(1, idx_u, cur_u.unsqueeze(1))
                else:
                    # Inside <IT> segment: score each candidate entity k in {0, 1} using frozen G[:, k] + G_it
                    B_prev8 = torch.matmul(P_out.unsqueeze(0), B_prev)
                    for k in (0, 1):
                        Gk_cur = G[:, k] + G_it
                        uk_cur = u[:, k] + u_it
                        mk_cur = _solve_ridge(Gk_cur, uk_cur, gamma)
                        sig_k = torch.linalg.solve(Gk_cur + float(gamma) * eye_mu, eye_mu)
                        e_k8 = (r_prev - torch.bmm(B_prev, mk_cur.unsqueeze(-1)).squeeze(-1)) @ P_out.T
                        S_k = sig2_8 * (eye_sub + torch.bmm(torch.bmm(B_prev8, sig_k), B_prev8.transpose(-1, -2)))
                        sol_k = torch.linalg.solve(S_k, e_k8.unsqueeze(-1)).squeeze(-1)
                        maha_k = (e_k8 * sol_k).sum(dim=-1)
                        _, logdet_k = torch.linalg.slogdet(S_k)
                        loglik_it[:, k] = loglik_it[:, k] - 0.5 * (maha_k + logdet_k)
                    G_it = G_it + btB_prev
                    u_it = u_it + btr_prev
                    it_route_preds_per_step.append(loglik_it.argmax(dim=-1).cpu().numpy())
            else:
                raise ValueError(mode)

        # At t == 20 (end of <IT> segment), E_obs-Router commits G_it, u_it to winning referent slot
        if t == 20 and mode == "e_obs_router":
            win_slot = loglik_it.argmax(dim=-1)  # [N]
            it_route_preds_t19 = win_slot.cpu().numpy()
            idx_g = win_slot.view(n, 1, 1, 1).expand(-1, 1, D_MU, D_MU)
            idx_u = win_slot.view(n, 1, 1).expand(-1, 1, D_MU)
            cur_g = G.gather(1, idx_g).squeeze(1) + G_it
            cur_u = u.gather(1, idx_u).squeeze(1) + u_it
            G.scatter_(1, idx_g, cur_g.unsqueeze(1))
            u.scatter_(1, idx_u, cur_u.unsqueeze(1))

        # Causal prediction at step t
        if mode == "no_router":
            G_pred, u_pred = G[:, 0], u[:, 0]
        elif mode == "recency":
            sl = explicit_slot[:, t] if is_explicit[0, t] else dist_slot
            G_pred = G.gather(1, sl.view(n, 1, 1, 1).expand(-1, 1, D_MU, D_MU)).squeeze(1)
            u_pred = u.gather(1, sl.view(n, 1, 1).expand(-1, 1, D_MU)).squeeze(1)
        else:
            if not in_it_seg:
                sl = explicit_slot[:, t]
                G_pred = G.gather(1, sl.view(n, 1, 1, 1).expand(-1, 1, D_MU, D_MU)).squeeze(1)
                u_pred = u.gather(1, sl.view(n, 1, 1).expand(-1, 1, D_MU)).squeeze(1)
            else:
                if t == 14:
                    # First step of <IT> before any transition: neutral prior (no distractor bias)
                    G_pred = torch.zeros(n, D_MU, D_MU, device=dev, dtype=dtype)
                    u_pred = torch.zeros(n, D_MU, device=dev, dtype=dtype)
                else:
                    sl = loglik_it.argmax(dim=-1)
                    G_pred = G.gather(1, sl.view(n, 1, 1, 1).expand(-1, 1, D_MU, D_MU)).squeeze(1) + G_it
                    u_pred = u.gather(1, sl.view(n, 1, 1).expand(-1, 1, D_MU)).squeeze(1) + u_it

        m_pred = _solve_ridge(G_pred, u_pred, gamma)
        z_t = b_seq[:, t] + torch.bmm(B_seq[:, t], m_pred.unsqueeze(-1)).squeeze(-1)
        lg_t = model.readout(z_t)
        tr_t = _rls_trace_from_G(G_pred, B_seq[:, t], gamma)
        temp_t = torch.sqrt(1.0 + float(kappa) * tr_t / float(D_SIGMA)).unsqueeze(-1)
        logits_bc.append(lg_t / temp_t)

    logits_np = torch.stack(logits_bc, dim=1).cpu().numpy()
    res: dict[str, Any] = {"slices": _protocol3_slices(logits_np, data["targets"])}
    if mode == "recency":
        res["it_routing_acc_final"] = float((data["distractor_slot"] == data["true_it_referent"]).mean())
    elif mode == "no_router":
        res["it_routing_acc_final"] = 0.0
    else:
        assert it_route_preds_t19 is not None
        res["it_routing_acc_final"] = float((it_route_preds_t19 == data["true_it_referent"]).mean())
        res["it_routing_acc_by_step"] = [
            float((p == data["true_it_referent"]).mean()) for p in it_route_preds_per_step
        ]
    return res


@torch.no_grad()
def eval_protocol3(
    dn_model: PosFreeGatedDeltaNetModel,
    ttt_model: PosFreeTTTLinearModel,
    rls_model: AffineStableRLSModel,
    seed: int,
    gamma: float,
    kappa: float,
    maha_stats: dict[str, Any],
) -> dict[str, Any]:
    """Run Protocol 3 (<IT> Pronoun Coreference Router) on Unseen entity pairs."""
    dev = get_device()
    data = generate_it_router_streams(seed=seed, n_episodes=128)
    x_raw = torch.tensor(data["tokens"], dtype=torch.long, device=dev)
    y_tgt = data["targets"]

    dn_model.eval()
    ttt_model.eval()
    rls_model.eval()

    dn_logits = dn_model.forward_clauses(x_raw).cpu().numpy()
    ttt_logits = ttt_model.forward_clauses(x_raw).cpu().numpy()

    return {
        "gated_deltanet": {"slices": _protocol3_slices(dn_logits, y_tgt)},
        "ttt_linear": {"slices": _protocol3_slices(ttt_logits, y_tgt)},
        "rls_no_router": _eval_rls_it_router_mode(
            rls_model, x_raw, data, gamma=gamma, kappa=kappa, maha_stats=maha_stats, mode="no_router"
        ),
        "rls_recency_heuristic": _eval_rls_it_router_mode(
            rls_model, x_raw, data, gamma=gamma, kappa=kappa, maha_stats=maha_stats, mode="recency"
        ),
        "rls_e_obs_it_router": _eval_rls_it_router_mode(
            rls_model, x_raw, data, gamma=gamma, kappa=kappa, maha_stats=maha_stats, mode="e_obs_router"
        ),
    }
