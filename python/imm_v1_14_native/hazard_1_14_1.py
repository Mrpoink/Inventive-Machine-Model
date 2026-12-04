"""Stage 1.14:1 Read-Only Causal Hazard Monitor on Locked T4 + F0."""

from __future__ import annotations

from typing import Any

import numpy as np

from imm_v1_11_1_stress.stats_utils import compute_ece_15, nll_acc_from_logits
from imm_v1_12_tournament.managers_1_12 import mackay_pi8_logits
from imm_v1_14_native.filters_1_14_2 import filter_flags_1_14, run_o1_streaming_114


def auroc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based AUROC (returns 0.5 for degenerate single-class slices)."""
    yt = np.asarray(labels, dtype=np.int64).reshape(-1)
    ys = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    ranks = np.empty_like(ys, dtype=np.float64)
    ys_s = ys[order]
    n = len(ys_s)
    i = 0
    while i < n:
        j = i + 1
        while j < n and ys_s[j] == ys_s[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    sum_pos_ranks = float(ranks[yt == 1].sum())
    return float((sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg))


def _combine_hazards(
    traces: dict[str, np.ndarray],
    stats: dict[str, tuple[float, float]],
) -> np.ndarray:
    z_sum = np.zeros_like(traces["h_fliplock"], dtype=np.float64)
    for hk in ("h_fliplock", "h_amnesia", "h_octant_split"):
        mu, sd = stats[hk]
        z = (traces[hk].astype(np.float64) - mu) / max(sd, 1e-6)
        z_sum = z_sum + np.maximum(z, 0.0)
    return z_sum


def run_hazard_monitor_1_14_1(
    t4_model: Any,
    suite: dict[str, dict[str, Any]],
    val_in: dict[str, dict[str, Any]],
    test_in: dict[str, dict[str, Any]],
    val_cache: dict[str, Any],
    test_cache: dict[str, Any],
    qout_stats: dict[str, Any],
    gates: dict[str, Any],
    f0_val_outs: dict[str, dict[str, Any]] | None = None,
    f0_test_outs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run strictly read-only causal hazard monitor on locked T4 + F0."""
    cfg_f0 = filter_flags_1_14("F0", gates)
    slices = ("S1", "S2", "S3", "S4")

    haz_val_outs = {
        sk: run_o1_streaming_114(t4_model, val_in[sk], qout_stats, cfg_f0, cache=val_cache[sk], return_hazard_traces=True)
        for sk in slices
    }
    haz_test_outs = {
        sk: run_o1_streaming_114(t4_model, test_in[sk], qout_stats, cfg_f0, cache=test_cache[sk], return_hazard_traces=True)
        for sk in slices
    }

    # Verify strict read-only invariance: max |logits_1_14_1 - logits_F0| == 0.0
    readonly_max_diff = 0.0
    if f0_val_outs is not None:
        for sk in slices:
            readonly_max_diff = max(readonly_max_diff, float(np.max(np.abs(haz_val_outs[sk]["logits"] - f0_val_outs[sk]["logits"]))))
    if f0_test_outs is not None:
        for sk in slices:
            readonly_max_diff = max(readonly_max_diff, float(np.max(np.abs(haz_test_outs[sk]["logits"] - f0_test_outs[sk]["logits"]))))
    assert readonly_max_diff == 0.0, f"Read-only violation in 1.14:1: {readonly_max_diff}"

    # Fit Val-only standardization stats across eval_mask[:, 1:] & ~reset_mask[:, 1:]
    norm_stats: dict[str, tuple[float, float]] = {}
    for hk in ("h_fliplock", "h_amnesia", "h_octant_split"):
        vals_l = []
        for sk in slices:
            sp = suite[sk]["val"]
            m_lead = sp.eval_mask[:, 1:] & (~sp.reset_mask[:, 1:])
            if m_lead.any():
                vals_l.append(haz_val_outs[sk]["hazard_traces"][hk][:, :-1][m_lead])
        arr = np.concatenate(vals_l, axis=0) if vals_l else np.zeros((1,), dtype=np.float64)
        norm_stats[hk] = (float(np.mean(arr)), max(float(np.std(arr)), 1e-6))

    val_h_comb = {sk: _combine_hazards(haz_val_outs[sk]["hazard_traces"], norm_stats) for sk in slices}
    test_h_comb = {sk: _combine_hazards(haz_test_outs[sk]["hazard_traces"], norm_stats) for sk in slices}

    # Fit non-negative eta_haz >= 0 strictly on Val NLL
    eta_grid = (0.0, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0, 4.0)
    best_eta, best_val_nll = 0.0, float("inf")
    val_tg_all = np.concatenate([suite[sk]["val"].targets[suite[sk]["val"].eval_mask] for sk in slices], axis=0)
    for eta in eta_grid:
        val_cal_l = []
        for sk in slices:
            sp = suite[sk]["val"]
            lv = haz_val_outs[sk]["logit_var"] * (1.0 + float(eta) * val_h_comb[sk][..., None])
            lc = mackay_pi8_logits(haz_val_outs[sk]["logits_raw"], lv)
            val_cal_l.append(lc[sp.eval_mask])
        nll_v = nll_acc_from_logits(np.concatenate(val_cal_l, axis=0), val_tg_all)["nll"]
        if nll_v < best_val_nll - 1e-12:
            best_val_nll = nll_v
            best_eta = float(eta)

    # Evaluate Lead-1 Pre-Failure AUROC (step t causal signal -> step t+1 failure) on Held-Test
    lead1_auroc: dict[str, dict[str, float]] = {}
    pooled_y: list[np.ndarray] = []
    pooled_scores: dict[str, list[np.ndarray]] = {
        "h_fliplock": [], "h_amnesia": [], "h_octant_split": [], "h_combined": []
    }
    for sk in slices:
        sp = suite[sk]["test"]
        m_lead = sp.eval_mask[:, 1:] & (~sp.reset_mask[:, 1:])
        preds_next = np.argmax(haz_test_outs[sk]["logits"][:, 1:, :], axis=-1)
        err_next = (preds_next != sp.targets[:, 1:]).astype(np.int64)
        y_sk = err_next[m_lead]
        pooled_y.append(y_sk)
        lead1_auroc[sk] = {}
        for hk in ("h_fliplock", "h_amnesia", "h_octant_split"):
            sc = haz_test_outs[sk]["hazard_traces"][hk][:, :-1][m_lead]
            pooled_scores[hk].append(sc)
            lead1_auroc[sk][hk] = auroc_score(y_sk, sc)
        sc_c = test_h_comb[sk][:, :-1][m_lead]
        pooled_scores["h_combined"].append(sc_c)
        lead1_auroc[sk]["h_combined"] = auroc_score(y_sk, sc_c)

    y_pool = np.concatenate(pooled_y, axis=0)
    lead1_auroc["pooled"] = {
        hk: auroc_score(y_pool, np.concatenate(pooled_scores[hk], axis=0))
        for hk in ("h_fliplock", "h_amnesia", "h_octant_split", "h_combined")
    }

    # Evaluate Held-Test ECE & NLL improvement from hazard-calibrated variance
    f0_logits_l, haz_logits_l, tg_l = [], [], []
    for sk in slices:
        sp = suite[sk]["test"]
        f0_logits_l.append(haz_test_outs[sk]["logits"][sp.eval_mask])
        lv_eff = haz_test_outs[sk]["logit_var"] * (1.0 + best_eta * test_h_comb[sk][..., None])
        lc_haz = mackay_pi8_logits(haz_test_outs[sk]["logits_raw"], lv_eff)
        haz_logits_l.append(lc_haz[sp.eval_mask])
        tg_l.append(sp.targets[sp.eval_mask])

    f0_cat = np.concatenate(f0_logits_l, axis=0)
    haz_cat = np.concatenate(haz_logits_l, axis=0)
    tg_cat = np.concatenate(tg_l, axis=0)

    f0_stats = nll_acc_from_logits(f0_cat, tg_cat)
    haz_stats = nll_acc_from_logits(haz_cat, tg_cat)
    ece_f0 = compute_ece_15(f0_cat, tg_cat)
    ece_haz = compute_ece_15(haz_cat, tg_cat)

    return {
        "readonly_logits_max_diff": readonly_max_diff,
        "eta_haz_val": best_eta,
        "norm_stats": {k: {"mean": v[0], "std": v[1]} for k, v in norm_stats.items()},
        "lead1_prefailure_auroc": lead1_auroc,
        "ece_f0": ece_f0,
        "ece_hazard": ece_haz,
        "hazard_ece_delta": float(ece_haz - ece_f0),
        "nll_f0": f0_stats["nll"],
        "nll_hazard": haz_stats["nll"],
        "hazard_nll_delta": float(haz_stats["nll"] - f0_stats["nll"]),
    }
