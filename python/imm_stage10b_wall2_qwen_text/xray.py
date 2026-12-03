"""Mandatory Mechanistic X-Ray Diagnostics for Stage 10b Wall 2."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from imm_stage10b_wall2_qwen_text.stats_utils import effective_rank


def _snr_state_over_phrasing(feats: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute between-state variance / within-state phrasing variance (Fisher SNR)."""
    x = feats.float().cpu().numpy()
    y = labels.cpu().numpy()
    mu_all = x.mean(axis=0)
    ss_between = 0.0
    ss_within = 0.0
    for c in np.unique(y):
        xc = x[y == c]
        if xc.shape[0] < 2:
            continue
        mu_c = xc.mean(axis=0)
        ss_between += float(xc.shape[0]) * float(np.sum((mu_c - mu_all) ** 2))
        ss_within += float(np.sum((xc - mu_c) ** 2))
    return float(ss_between / max(ss_within, 1e-8))


def compute_xray_diagnostics(
    xray_b1: dict[str, Any],
    xray_b2: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute all 8 required mechanistic X-Ray probes."""
    h_mid_test = xray_b1["h_mid_test"]
    e_obs_test = xray_b1["e_obs_test"]
    ny_test = xray_b1["next_state_test"]

    h_erank = effective_rank(h_mid_test)
    e_erank = effective_rank(e_obs_test)
    snr_hmid = _snr_state_over_phrasing(h_mid_test, ny_test)
    snr_eobs = _snr_state_over_phrasing(e_obs_test, ny_test)

    # Task B2 stream probes on Held-Test
    upd_spikes: list[float] = []
    fil_spikes: list[float] = []
    ku_trigger_hits: list[float] = []
    em_max_probs: list[float] = []
    active_cabs_list: list[float] = []
    ans_gates: list[float] = []
    fil_gates: list[float] = []

    for d in xray_b2:
        xm = d["xray_meta"]
        is_own = xm["turn_is_own"]
        is_ans = xm["turn_has_ans"]
        is_upd = xm["turn_is_update"]
        t_len = int(is_own.shape[0])

        spikes = d["cusum_spikes"][:t_len]
        trigs = d["cusum_triggers"][:t_len]
        wg = (d["write_gates"][:t_len] * d["chi2_pass"][:t_len])
        resp = d["resp_seq"][:t_len]
        active_cabs_list.append(float(d["active_cabs"]))

        is_filler = ~is_own
        if bool(is_filler.any()):
            fil_spikes.extend(spikes[is_filler].tolist())
            fil_gates.extend(wg[is_filler].tolist())
        if bool(is_ans.any()):
            ans_gates.extend(wg[is_ans].tolist())
            em_max_probs.extend(resp[is_ans].max(dim=-1).values.tolist())
        if bool(is_upd.any()):
            upd_spikes.extend(spikes[is_upd].tolist())
            first_upd = int(torch.where(is_upd)[0][0].item())
            hit = bool(trigs[max(0, first_upd - 1) :].any().item())
            ku_trigger_hits.append(1.0 if hit else 0.0)

    mean_upd_spike = float(np.mean(upd_spikes)) if upd_spikes else 0.0
    mean_fil_spike = float(np.mean(fil_spikes)) if fil_spikes else 1.0
    mean_ans_gate = float(np.mean(ans_gates)) if ans_gates else 0.0
    mean_fil_gate = float(np.mean(fil_gates)) if fil_gates else 1.0

    return {
        "h_mid_erank": float(h_erank),
        "e_obs_erank": float(e_erank),
        "erank_ratio_eobs_over_hmid": float(e_erank / max(h_erank, 1e-6)),
        "snr_state_over_phrasing_hmid": float(snr_hmid),
        "snr_state_over_phrasing": float(snr_eobs),
        "propara_mdl_auroc": float(xray_b1["propara_mdl_auroc"]),
        "propara_r2_mdl_auroc_ref": 0.4304,
        "cusum_update_vs_filler_spike_ratio": float(mean_upd_spike / max(mean_fil_spike, 1e-6)),
        "cusum_update_trigger_recall": float(np.mean(ku_trigger_hits)) if ku_trigger_hits else 0.0,
        "online_em_pronoun_max_prob": float(np.mean(em_max_probs)) if em_max_probs else 0.0,
        "hardchi2_active_cabs_per_user": float(np.mean(active_cabs_list)) if active_cabs_list else 0.0,
        "hybridkv_ans_vs_filler_gate_ratio": float(mean_ans_gate / max(mean_fil_gate, 1e-6)),
    }
