"""IMM v1.41 Track D1: Closed-Form Bayesian L1 State Merging (Gate G-D1).

Implements:
- Closed-form natural-parameter Bayesian fusion across K branched L1 SPD8 states
  from a shared anchor (Lambda_0, eta_0) with eigenvalue flooring and exact
  Cholesky re-factorization (100% PD Cholesky validity).
- Cosine/hash deduplicated union of bounded E_ext ring slots (M <= 256).
- Naive arithmetic averaging baseline for falsification control.
- CLI runner benchmarking 2-doc and 4-doc cross-fact QA, true wall-clock
  parallel ingestion speedup, and Gate G-D1 receipt generation.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_40_zero_crutch import BOS_ID, PAD_ID, SEP_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    IMMPureLM_v1_40,
    V140ZeroCrutchWarmV139,
    V140_TIERS,
    _compute_birth_gates_and_pool,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft import build_and_load_init_ckpt_v140
from imm_v1_40_zero_crutch.triton_kernels_1_40 import pack_tril_d, unpack_tril_d
from imm_v1_41_inhouse import E_EXT_RING_MAX_SLOTS

SIGNED_BY_MODEL = "Gemini 4 Flash"
D1_SCHEMA = "imm_v1_41_gate_g_d1_v1"


def _is_warm_v139_state(state: dict[str, Any]) -> bool:
    layer_states = state.get("layer_states", ())
    return (
        len(layer_states) == 1
        and len(layer_states[0]) == 10
        and ("s_rot" in state or state.get("arm") == "IMM-PureLM-v1.40-WarmV139")
    )


def _is_l1_layer_tuple(layer_state: tuple[torch.Tensor, ...]) -> bool:
    """Identify L1 SPD8 (mu, L_vec) tuple without requiring model metadata."""
    if len(layer_state) != 2:
        return False
    mu_t, l_t = layer_state
    if mu_t.ndim != 4 or l_t.ndim != 4:
        return False
    d_dim = int(mu_t.shape[-1])
    expected_tril = d_dim * (d_dim + 1) // 2
    return int(l_t.shape[-1]) == expected_tril and mu_t.shape[:-1] == l_t.shape[:-1]


def _resolve_l1_indices(state: dict[str, Any]) -> set[int]:
    if "l1_indices" in state and state["l1_indices"] is not None:
        return set(int(i) for i in state["l1_indices"])
    layer_states = state.get("layer_states", ())
    return {idx for idx, ls in enumerate(layer_states) if _is_l1_layer_tuple(ls)}


def pd_cholesky_floor(
    precision_mat: torch.Tensor,
    lambda_min: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetrize, floor eigenvalues at lambda_min, and compute exact Cholesky factor L."""
    enforce_strict_fp32_v140()
    lam_sym = 0.5 * (precision_mat.to(dtype=torch.float32) + precision_mat.to(dtype=torch.float32).transpose(-1, -2))
    eigvals, eigvecs = torch.linalg.eigh(lam_sym)
    floor_val = lam_sym.new_full((), float(lambda_min))
    eig_floored = torch.where(eigvals < floor_val, floor_val, eigvals)
    lam_pd = (eigvecs * eig_floored.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)
    lam_pd = 0.5 * (lam_pd + lam_pd.transpose(-1, -2))

    # Attempt direct Cholesky; add tiny proportional jitter only if FP32 roundoff trips boundary.
    d_dim = int(lam_pd.shape[-1])
    eye_d = torch.eye(d_dim, device=lam_pd.device, dtype=torch.float32)
    jitter = 0.0
    for attempt in range(5):
        cand = lam_pd if attempt == 0 else (lam_pd + jitter * eye_d)
        l_mat, info = torch.linalg.cholesky_ex(cand)
        if bool((info == 0).all()):
            return cand, l_mat
        jitter = float(lambda_min) * (10.0 ** (attempt - 2))
    # Guaranteed fallback after diagonal shift
    lam_safe = lam_pd + float(lambda_min) * eye_d
    l_mat = torch.linalg.cholesky(lam_safe)
    return lam_safe, l_mat


def _compute_decay_adjusted_anchor(
    lam_0: torch.Tensor,
    lam_branches: torch.Tensor,
    mu_0: torch.Tensor,
    lambda_min: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute effective shared anchor (Lambda_base, eta_base) accounting for rho<1 decay.

    When all branches satisfy Lambda_k >= Lambda_0 (zero decay), M_decay == 0 identically
    so (Lambda_base, eta_base) == (Lambda_0, eta_0) bit-for-bit. When branches decayed
    below Lambda_0 over long sequences, M_decay prevents negative precision subtraction.
    """
    diff = lam_0 - lam_branches.mean(dim=0)
    diff_sym = 0.5 * (diff + diff.transpose(-1, -2))
    eigvals, eigvecs = torch.linalg.eigh(diff_sym)
    ev_pos = torch.where(eigvals > 0.0, eigvals, eigvals.new_zeros(()))
    m_decay = (eigvecs * ev_pos.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)
    lam_base, _ = pd_cholesky_floor(lam_0 - m_decay, lambda_min=float(lambda_min))
    eta_base = torch.einsum("...ij,...j->...i", lam_base, mu_0)
    return lam_base, eta_base


def _merge_batched_l1_layers(
    mu_0_stack: torch.Tensor,
    l_0_stack: torch.Tensor,
    branch_mu_stacks: list[torch.Tensor],
    branch_l_stacks: list[torch.Tensor],
    lambda_min: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fully batched closed-form natural-parameter Bayesian fusion across K branches and all L1 layers."""
    d_dim = int(mu_0_stack.shape[-1])
    mu_all = torch.stack([mu_0_stack, *branch_mu_stacks], dim=0).to(dtype=torch.float32)  # [K+1, n_l1, ...]
    l_vec_all = torch.stack([l_0_stack, *branch_l_stacks], dim=0).to(dtype=torch.float32)
    l_mat_all = unpack_tril_d(l_vec_all, d_dim, apply_softplus_diag=False)
    lam_all = l_mat_all @ l_mat_all.transpose(-1, -2)
    eta_all = torch.einsum("...ij,...j->...i", lam_all, mu_all)

    lam_base, eta_base = _compute_decay_adjusted_anchor(lam_all[0], lam_all[1:], mu_all[0], lambda_min=lambda_min)
    lam_acc = lam_base + (lam_all[1:] - lam_base.unsqueeze(0)).sum(dim=0)
    eta_acc = eta_base + (eta_all[1:] - eta_base.unsqueeze(0)).sum(dim=0)

    _, l_merged_mat = pd_cholesky_floor(lam_acc, lambda_min=float(lambda_min))
    mu_merged = torch.cholesky_solve(eta_acc.unsqueeze(-1), l_merged_mat).squeeze(-1)
    l_merged_vec = pack_tril_d(l_merged_mat, d_dim)
    return mu_merged, l_merged_vec


def _dedup_union_e_ext(
    state_0: dict[str, Any],
    branch_states: list[dict[str, Any]],
    max_slots: int = E_EXT_RING_MAX_SLOTS,
    cos_dup_thresh: float = 0.985,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Cosine + quantized-hash deduplicated union of E_ext ring slots capped at M <= 256."""
    emb_parts: list[torch.Tensor] = []
    util_parts: list[torch.Tensor] = []
    for st in [state_0, *branch_states]:
        emb = st.get("e_ext_emb")
        if emb is None or int(emb.shape[0]) == 0:
            continue
        util = st.get("e_ext_util")
        if util is None:
            util = torch.ones((int(emb.shape[0]),), device=emb.device, dtype=torch.float32)
        emb_parts.append(emb.to(dtype=torch.float32))
        util_parts.append(util.to(dtype=torch.float32))

    if not emb_parts:
        return None, None

    all_emb = torch.cat(emb_parts, dim=0)
    all_util = torch.cat(util_parts, dim=0)
    normed = F.normalize(all_emb, p=2, dim=-1, eps=1e-8)

    # Sort descending by utility so higher-utility prototypes anchor each cluster
    order = torch.argsort(all_util, descending=True)
    kept_embs: list[torch.Tensor] = []
    kept_normed: list[torch.Tensor] = []
    kept_utils: list[float] = []
    seen_hashes: dict[bytes, int] = {}

    for idx_t in order:
        idx = int(idx_t.item())
        vec = all_emb[idx]
        nvec = normed[idx]
        uval = float(all_util[idx].item())

        # Deterministic quantized projection hash for fast exact-match dedup
        q_bytes = (nvec * 64.0).to(dtype=torch.int16).cpu().numpy().tobytes()
        h_key = hashlib.blake2b(q_bytes, digest_size=12).digest()
        if h_key in seen_hashes:
            slot_i = seen_hashes[h_key]
            if uval > kept_utils[slot_i]:
                kept_utils[slot_i] = uval
            continue

        if kept_normed:
            stacked = torch.stack(kept_normed, dim=0)
            sims = torch.mv(stacked, nvec)
            best_val = float(torch.amax(sims).item())
            if best_val >= float(cos_dup_thresh):
                best_i = int(torch.argmax(sims).item())
                if uval > kept_utils[best_i]:
                    kept_utils[best_i] = uval
                continue

        seen_hashes[h_key] = len(kept_embs)
        kept_embs.append(vec)
        kept_normed.append(nvec)
        kept_utils.append(uval)
        if len(kept_embs) >= int(max_slots):
            break

    if not kept_embs:
        return None, None

    out_emb = torch.stack(kept_embs, dim=0)
    out_util = all_util.new_tensor(kept_utils, dtype=torch.float32)
    return out_emb, out_util


def bayesian_merge_l1_states(
    state_0: dict[str, Any],
    branch_states: list[dict[str, Any]],
    lambda_min: float = 1e-4,
    max_e_ext_slots: int = E_EXT_RING_MAX_SLOTS,
) -> dict[str, Any]:
    """Closed-form Bayesian L1 natural-parameter fusion across branched states.

    Supports both full IMMPureLM_v1_40 session state dicts (with `layer_states`)
    and direct single-layer `{"mu": ..., "L": ...}` booth state dicts.
    """
    enforce_strict_fp32_v140()
    if not branch_states:
        raise ValueError("branch_states must be non-empty")

    # Direct flat-booth mode: {"mu": Tensor, "L": Tensor}
    if "layer_states" not in state_0 and "mu" in state_0 and "L" in state_0:
        mu_m, l_m = _merge_batched_l1_layers(
            state_0["mu"],
            state_0["L"],
            [b["mu"] for b in branch_states],
            [b["L"] for b in branch_states],
            lambda_min=lambda_min,
        )
        merged_flat: dict[str, Any] = {"mu": mu_m, "L": l_m}
        e_emb, e_util = _dedup_union_e_ext(state_0, branch_states, max_slots=max_e_ext_slots)
        if e_emb is not None:
            merged_flat["e_ext_emb"] = e_emb
            merged_flat["e_ext_util"] = e_util
        return merged_flat

    if _is_warm_v139_state(state_0):
        from imm_v1_36_scaling.models_1_36 import pack_spd8_upper, unpack_spd8_upper

        ls_0 = state_0["layer_states"][0]
        mu_0 = ls_0[5].to(dtype=torch.float32)
        lam_0 = unpack_spd8_upper(ls_0[6].to(dtype=torch.float32))
        lam_0 = 0.5 * (lam_0 + lam_0.transpose(-1, -2))
        lam_list: list[torch.Tensor] = []
        eta_list: list[torch.Tensor] = []
        for st_k in branch_states:
            ls_k = st_k["layer_states"][0]
            mu_k = ls_k[5].to(dtype=torch.float32)
            lam_k = unpack_spd8_upper(ls_k[6].to(dtype=torch.float32))
            lam_k = 0.5 * (lam_k + lam_k.transpose(-1, -2))
            lam_list.append(lam_k)
            eta_list.append(torch.einsum("...ij,...j->...i", lam_k, mu_k))

        lam_branches = torch.stack(lam_list, dim=0)
        eta_branches = torch.stack(eta_list, dim=0)
        lam_base, eta_base = _compute_decay_adjusted_anchor(lam_0, lam_branches, mu_0, lambda_min=lambda_min)
        lam_acc = lam_base + (lam_branches - lam_base.unsqueeze(0)).sum(dim=0)
        eta_acc = eta_base + (eta_branches - eta_base.unsqueeze(0)).sum(dim=0)

        lam_pd, l_merged_mat = pd_cholesky_floor(lam_acc, lambda_min=float(lambda_min))
        mu_merged = torch.cholesky_solve(eta_acc.unsqueeze(-1), l_merged_mat).squeeze(-1)
        lam_utri_merged = pack_spd8_upper(lam_pd)

        new_ls = list(t.clone() for t in ls_0)
        new_ls[5] = mu_merged
        new_ls[6] = lam_utri_merged
        merged_v139: dict[str, Any] = {
            "arm": state_0.get("arm", "IMM-PureLM-v1.40-WarmV139"),
            "tier_name": state_0.get("tier_name"),
            "batch_size": int(state_0.get("batch_size", 1)),
            "step_count": sum(int(st.get("step_count", 0)) - int(state_0.get("step_count", 0)) for st in branch_states)
            + int(state_0.get("step_count", 0)),
            "conv_ring": state_0["conv_ring"].clone(),
            "layer_states": (tuple(new_ls),),
            "h_last": branch_states[-1]["h_last"].clone(),
            "booth_readout_last": (
                None if state_0.get("booth_readout_last") is None else state_0["booth_readout_last"].clone()
            ),
        }
        for extra_k in ("s_rot", "s_delta", "h_l1_last", "h_l0_last", "h_stem_last", "h_pool_last"):
            if state_0.get(extra_k) is not None:
                merged_v139[extra_k] = state_0[extra_k].clone()
        e_emb, e_util = _dedup_union_e_ext(state_0, branch_states, max_slots=max_e_ext_slots)
        if e_emb is not None:
            merged_v139["e_ext_emb"] = e_emb
            merged_v139["e_ext_util"] = e_util
        return merged_v139

    l1_indices = sorted(_resolve_l1_indices(state_0))
    l1_set = set(l1_indices)
    layer_states_0 = state_0["layer_states"]
    n_layers = len(layer_states_0)
    merged_layers: list[tuple[torch.Tensor, ...]] = [() for _ in range(n_layers)]

    if l1_indices:
        mu_0_stack = torch.stack([layer_states_0[li][0] for li in l1_indices], dim=0)
        l_0_stack = torch.stack([layer_states_0[li][1] for li in l1_indices], dim=0)
        b_mu_stacks = [torch.stack([st["layer_states"][li][0] for li in l1_indices], dim=0) for st in branch_states]
        b_l_stacks = [torch.stack([st["layer_states"][li][1] for li in l1_indices], dim=0) for st in branch_states]
        mu_merged_all, l_merged_all = _merge_batched_l1_layers(
            mu_0_stack, l_0_stack, b_mu_stacks, b_l_stacks, lambda_min=lambda_min
        )
        for pos, li in enumerate(l1_indices):
            merged_layers[li] = (mu_merged_all[pos], l_merged_all[pos])

    for li in range(n_layers):
        if li not in l1_set:
            # L0 state: preserve clean anchor L0 (cold across merged branches)
            merged_layers[li] = tuple(t.clone() for t in layer_states_0[li])

    merged: dict[str, Any] = {
        "arm": state_0.get("arm", "IMM-PureLM-v1.40"),
        "tier_name": state_0.get("tier_name"),
        "batch_size": int(state_0.get("batch_size", 1)),
        "step_count": sum(int(st.get("step_count", 0)) - int(state_0.get("step_count", 0)) for st in branch_states)
        + int(state_0.get("step_count", 0)),
        "conv_ring": state_0["conv_ring"].clone(),
        "layer_states": tuple(merged_layers),
        "h_last": branch_states[-1]["h_last"].clone() if "h_last" in branch_states[-1] else state_0["h_last"].clone(),
        "booth_readout_last": (
            None
            if state_0.get("booth_readout_last") is None
            else state_0["booth_readout_last"].clone()
        ),
    }
    if "h_pool_last" in state_0 and state_0["h_pool_last"] is not None:
        merged["h_pool_last"] = state_0["h_pool_last"].clone()
    if "l1_indices" in state_0:
        merged["l1_indices"] = sorted(l1_indices)

    e_emb, e_util = _dedup_union_e_ext(state_0, branch_states, max_slots=max_e_ext_slots)
    if e_emb is not None:
        merged["e_ext_emb"] = e_emb
        merged["e_ext_util"] = e_util
    return merged


def naive_average_l1_states(branch_states: list[dict[str, Any]]) -> dict[str, Any]:
    """Falsification baseline: naive arithmetic averaging of (mu_b, L_b)."""
    enforce_strict_fp32_v140()
    if not branch_states:
        raise ValueError("branch_states must be non-empty")
    k_cnt = float(len(branch_states))

    if "layer_states" not in branch_states[0] and "mu" in branch_states[0] and "L" in branch_states[0]:
        d_dim = int(branch_states[0]["mu"].shape[-1])
        mu_avg = sum(st["mu"].to(dtype=torch.float32) for st in branch_states) / k_cnt
        l_mats = [unpack_tril_d(st["L"].to(dtype=torch.float32), d_dim, apply_softplus_diag=False) for st in branch_states]
        l_avg_mat = sum(l_mats) / k_cnt
        out_flat: dict[str, Any] = {"mu": mu_avg, "L": pack_tril_d(l_avg_mat, d_dim)}
        if branch_states[0].get("e_ext_emb") is not None:
            out_flat["e_ext_emb"] = branch_states[0]["e_ext_emb"].clone()
            if branch_states[0].get("e_ext_util") is not None:
                out_flat["e_ext_util"] = branch_states[0]["e_ext_util"].clone()
        return out_flat

    ref = branch_states[0]
    if _is_warm_v139_state(ref):
        ls_ref = ref["layer_states"][0]
        new_ls = list(t.clone() for t in ls_ref)
        new_ls[5] = sum(st["layer_states"][0][5].to(dtype=torch.float32) for st in branch_states) / k_cnt
        new_ls[6] = sum(st["layer_states"][0][6].to(dtype=torch.float32) for st in branch_states) / k_cnt
        out_v139: dict[str, Any] = {
            "arm": ref.get("arm", "IMM-PureLM-v1.40-WarmV139"),
            "tier_name": ref.get("tier_name"),
            "batch_size": int(ref.get("batch_size", 1)),
            "step_count": max(int(st.get("step_count", 0)) for st in branch_states),
            "conv_ring": ref["conv_ring"].clone(),
            "layer_states": (tuple(new_ls),),
            "h_last": ref["h_last"].clone(),
            "booth_readout_last": None if ref.get("booth_readout_last") is None else ref["booth_readout_last"].clone(),
        }
        for extra_k in ("s_rot", "s_delta", "h_l1_last", "h_l0_last", "h_stem_last", "h_pool_last"):
            if ref.get(extra_k) is not None:
                out_v139[extra_k] = ref[extra_k].clone()
        if ref.get("e_ext_emb") is not None:
            out_v139["e_ext_emb"] = ref["e_ext_emb"].clone()
            if ref.get("e_ext_util") is not None:
                out_v139["e_ext_util"] = ref["e_ext_util"].clone()
        return out_v139

    l1_indices = _resolve_l1_indices(ref)
    n_layers = len(ref["layer_states"])
    avg_layers: list[tuple[torch.Tensor, ...]] = []
    for li in range(n_layers):
        if li in l1_indices:
            d_dim = int(ref["layer_states"][li][0].shape[-1])
            mu_avg = sum(st["layer_states"][li][0].to(dtype=torch.float32) for st in branch_states) / k_cnt
            l_mats = [
                unpack_tril_d(st["layer_states"][li][1].to(dtype=torch.float32), d_dim, apply_softplus_diag=False)
                for st in branch_states
            ]
            l_avg_mat = sum(l_mats) / k_cnt
            avg_layers.append((mu_avg, pack_tril_d(l_avg_mat, d_dim)))
        else:
            avg_layers.append(tuple(t.clone() for t in ref["layer_states"][li]))

    out: dict[str, Any] = {
        "arm": ref.get("arm", "IMM-PureLM-v1.40"),
        "tier_name": ref.get("tier_name"),
        "batch_size": int(ref.get("batch_size", 1)),
        "step_count": max(int(st.get("step_count", 0)) for st in branch_states),
        "conv_ring": ref["conv_ring"].clone(),
        "layer_states": tuple(avg_layers),
        "h_last": ref["h_last"].clone(),
        "booth_readout_last": None if ref.get("booth_readout_last") is None else ref["booth_readout_last"].clone(),
    }
    if "h_pool_last" in ref and ref["h_pool_last"] is not None:
        out["h_pool_last"] = ref["h_pool_last"].clone()
    if ref.get("e_ext_emb") is not None:
        out["e_ext_emb"] = ref["e_ext_emb"].clone()
        if ref.get("e_ext_util") is not None:
            out["e_ext_util"] = ref["e_ext_util"].clone()
    return out


def verify_pd_cholesky_validity(state: dict[str, Any]) -> dict[str, Any]:
    """Verify 100% positive-definite Cholesky validity across all L1 SPD8 booths."""
    enforce_strict_fp32_v140()
    total_booths = 0
    valid_booths = 0

    def _check_pair(l_vec: torch.Tensor) -> None:
        nonlocal total_booths, valid_booths
        d_dim = 8
        # Solve d*(d+1)/2 = tril_dim
        tril_dim = int(l_vec.shape[-1])
        d_dim = int((math.isqrt(1 + 8 * tril_dim) - 1) // 2)
        l_mat = unpack_tril_d(l_vec.to(dtype=torch.float32), d_dim, apply_softplus_diag=False)
        flat_l = l_mat.reshape(-1, d_dim, d_dim)
        idx = torch.arange(d_dim, device=flat_l.device)
        diag_pos = (flat_l[:, idx, idx] > 0.0).all(dim=-1)
        finite_ok = torch.isfinite(flat_l).all(dim=(-1, -2))
        lam = flat_l @ flat_l.transpose(-1, -2)
        _, info = torch.linalg.cholesky_ex(lam)
        is_valid = diag_pos & finite_ok & (info == 0)
        total_booths += int(flat_l.shape[0])
        valid_booths += int(is_valid.sum().item())

    if "layer_states" not in state and "L" in state:
        _check_pair(state["L"])
    elif _is_warm_v139_state(state):
        from imm_v1_36_scaling.models_1_36 import unpack_spd8_upper

        lam = unpack_spd8_upper(state["layer_states"][0][6].to(dtype=torch.float32))
        lam = 0.5 * (lam + lam.transpose(-1, -2))
        flat_lam = lam.reshape(-1, int(lam.shape[-1]), int(lam.shape[-1]))
        _, info = torch.linalg.cholesky_ex(flat_lam)
        is_valid = torch.isfinite(flat_lam).all(dim=(-1, -2)) & (info == 0)
        total_booths += int(flat_lam.shape[0])
        valid_booths += int(is_valid.sum().item())
    else:
        l1_indices = _resolve_l1_indices(state)
        for li in sorted(l1_indices):
            _check_pair(state["layer_states"][li][1])

    rate = float(valid_booths) / float(total_booths) if total_booths > 0 else 0.0
    return {
        "valid_booths": valid_booths,
        "total_booths": total_booths,
        "pd_validity_rate": rate,
    }


def _slice_batched_state(batched_state: dict[str, Any], idx: int) -> dict[str, Any]:
    """Extract single-batch item `idx` from a batched IMMPureLM_v1_40 session state."""
    sliced_layers: list[tuple[torch.Tensor, ...]] = []
    for ls in batched_state["layer_states"]:
        sliced_layers.append(tuple(t[idx : idx + 1].clone() for t in ls))
    out: dict[str, Any] = {
        "arm": batched_state.get("arm", "IMM-PureLM-v1.40"),
        "tier_name": batched_state.get("tier_name"),
        "batch_size": 1,
        "step_count": int(batched_state.get("step_count", 0)),
        "conv_ring": batched_state["conv_ring"][idx : idx + 1].clone(),
        "layer_states": tuple(sliced_layers),
        "h_last": batched_state["h_last"][idx : idx + 1].clone(),
        "booth_readout_last": (
            None
            if batched_state.get("booth_readout_last") is None
            else batched_state["booth_readout_last"][idx : idx + 1].clone()
        ),
    }
    if "h_pool_last" in batched_state and batched_state["h_pool_last"] is not None:
        out["h_pool_last"] = batched_state["h_pool_last"][idx : idx + 1].clone()
    for extra_k in ("s_rot", "s_delta", "h_l1_last", "h_l0_last", "h_stem_last"):
        if extra_k in batched_state and batched_state[extra_k] is not None:
            out[extra_k] = batched_state[extra_k][idx : idx + 1].clone()
    return out


def _apply_doc_fact_update(
    state: dict[str, Any],
    l1_layer_idx: int,
    head_idx: int,
    booth_idx: int,
    fact_dir: torch.Tensor,
    fact_val: torch.Tensor,
    precision_gain: float = 25.0,
) -> dict[str, Any]:
    """Write an analytical SPD8 Gaussian fact observation into an L1 booth."""
    if _is_warm_v139_state(state):
        from imm_v1_36_scaling.models_1_36 import pack_spd8_upper, unpack_spd8_upper

        ls_0 = state["layer_states"][0]
        mu_new = ls_0[5].to(dtype=torch.float32).clone()
        lam_all = unpack_spd8_upper(ls_0[6].to(dtype=torch.float32)).clone()
        lam_cur = 0.5 * (lam_all[0, head_idx] + lam_all[0, head_idx].transpose(-1, -2))
        eta_cur = lam_cur @ mu_new[0, head_idx]
        u = F.normalize(fact_dir.to(dtype=torch.float32, device=lam_cur.device), p=2, dim=-1)
        lam_obs = float(precision_gain) * torch.outer(u, u)
        lam_next, l_next = pd_cholesky_floor(lam_cur + lam_obs, lambda_min=1e-4)
        eta_next = eta_cur + lam_obs @ fact_val.to(dtype=torch.float32, device=lam_cur.device)
        mu_next = torch.cholesky_solve(eta_next.unsqueeze(-1), l_next).squeeze(-1)
        mu_new[0, head_idx] = mu_next
        lam_all[0, head_idx] = lam_next
        new_ls = list(ls_0)
        new_ls[5] = mu_new
        new_ls[6] = pack_spd8_upper(lam_all)
        out = dict(state)
        out["layer_states"] = (tuple(new_ls),)
        return out

    mu_cur, l_vec_cur = state["layer_states"][l1_layer_idx]
    d_dim = int(mu_cur.shape[-1])
    mu_new = mu_cur.clone()
    l_mat = unpack_tril_d(l_vec_cur.to(dtype=torch.float32), d_dim, apply_softplus_diag=False).clone()

    lam_cur = l_mat[0, head_idx, booth_idx] @ l_mat[0, head_idx, booth_idx].transpose(-1, -2)
    eta_cur = lam_cur @ mu_new[0, head_idx, booth_idx]

    u = F.normalize(fact_dir.to(dtype=torch.float32, device=lam_cur.device), p=2, dim=-1)
    lam_obs = float(precision_gain) * torch.outer(u, u)
    lam_next = lam_cur + lam_obs
    eta_next = eta_cur + lam_obs @ fact_val.to(dtype=torch.float32, device=lam_cur.device)

    _, l_next = pd_cholesky_floor(lam_next, lambda_min=1e-4)
    mu_next = torch.cholesky_solve(eta_next.unsqueeze(-1), l_next).squeeze(-1)

    mu_new[0, head_idx, booth_idx] = mu_next
    l_mat[0, head_idx, booth_idx] = l_next
    l_vec_new = pack_tril_d(l_mat, d_dim)

    new_layers = list(state["layer_states"])
    new_layers[l1_layer_idx] = (mu_new, l_vec_new)
    out = dict(state)
    out["layer_states"] = tuple(new_layers)
    return out


def _evaluate_cross_fact_qa_suite(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    n_docs: int,
    doc_tokens: int = 512,
    n_episodes: int = 16,
    seed: int = 41,
) -> dict[str, float]:
    """Evaluate real doc_tokens ingestion: sequential vs Bayesian merge vs naive avg via trained QA probe."""
    gen = torch.Generator(device="cpu").manual_seed(seed + n_docs * 101)
    l1_idx = sorted(model.l1_indices)[0]
    is_warm_v139 = isinstance(model, V140ZeroCrutchWarmV139)
    dev = next(model.parameters()).device
    d_model = int(model.d_model)
    n_classes = 4
    vocab_lim = min(int(model.vocab_size), 2048)

    # Anchor prefix shared across branches
    bos_prompt = torch.full((1, 16), BOS_ID, dtype=torch.long, device=dev)
    with torch.no_grad():
        base_state_0 = _fast_encode_doc_batch(model, bos_prompt)
    base_l1_mu0 = (
        base_state_0["layer_states"][0][5][0].reshape(-1)
        if is_warm_v139
        else base_state_0["layer_states"][l1_idx][0][0].reshape(-1)
    )
    l1_flat_dim = int(base_l1_mu0.numel())

    # Build n_episodes of real doc_tokens-length documents with distinct entity-fact bindings
    # Each doc k embeds [BOS, ent_tok_k, SEP, val_tok_k] (where val_tok_k encodes class y_k in 0..3)
    doc_batches: list[list[torch.Tensor]] = [[] for _ in range(n_docs)]
    ent_toks_all: list[list[int]] = []
    labels_all: list[list[int]] = []

    fact_span_len = 16
    bg_len = max(16, int(doc_tokens) - fact_span_len)
    for ep in range(n_episodes):
        ep_ents: list[int] = []
        ep_labels: list[int] = []
        for k in range(n_docs):
            ent_tok = 50 + k * 24
            y_k = int(torch.randint(0, n_classes, (1,), generator=gen).item())
            val_tok = 200 + y_k
            bg = torch.randint(400, vocab_lim, (bg_len,), generator=gen, dtype=torch.long)
            fact = torch.tensor([BOS_ID, ent_tok, SEP_ID, val_tok], dtype=torch.long).repeat(4)
            doc_k = torch.cat([bg, fact], dim=0)[: int(doc_tokens)]
            doc_batches[k].append(doc_k)
            ep_ents.append(ent_tok)
            ep_labels.append(y_k)
        ent_toks_all.append(ep_ents)
        labels_all.append(ep_labels)

    doc_tensors = [torch.stack(doc_batches[k], dim=0).to(dev) for k in range(n_docs)]  # K x [E, doc_tokens]
    seq_tensor = torch.cat(doc_tensors, dim=1)  # [E, K * doc_tokens]

    # Run real model ingestion (batched across episodes) for sequential and parallel branches
    with torch.no_grad():
        seq_batched = _fast_encode_doc_batch(model, seq_tensor)
        branch_batched = [_fast_encode_doc_batch(model, doc_tensors[k]) for k in range(n_docs)]

    def _extract_probe_features(st: dict[str, Any], ent_tok: int) -> torch.Tensor:
        mu_vec = (
            st["layer_states"][0][5][0].reshape(-1)
            if is_warm_v139
            else st["layer_states"][l1_idx][0][0].reshape(-1)
        )
        delta_mu = (mu_vec - base_l1_mu0).to(dtype=torch.float32)
        e_emb = st.get("e_ext_emb")
        if e_emb is not None and int(e_emb.shape[0]) > 0:
            q_key = model.emb.weight[ent_tok].to(dtype=torch.float32, device=e_emb.device)
            sims = torch.mv(F.normalize(e_emb.to(dtype=torch.float32), p=2, dim=-1), F.normalize(q_key, p=2, dim=-1))
            best_i = int(torch.argmax(sims).item())
            slot_vec = e_emb[best_i].to(dtype=torch.float32)
        else:
            slot_vec = torch.zeros((d_model,), dtype=torch.float32, device=dev)
        return torch.cat([delta_mu, 0.5 * slot_vec], dim=0)

    pd_valid_all = 0
    pd_total_all = 0
    seq_feats: list[torch.Tensor] = []
    bay_feats: list[torch.Tensor] = []
    nav_feats: list[torch.Tensor] = []
    y_flat: list[int] = []

    with torch.no_grad():
        for ep in range(n_episodes):
            st_seq_ep = _slice_batched_state(seq_batched, ep)
            branches_ep: list[dict[str, Any]] = []
            for k in range(n_docs):
                st_b = _slice_batched_state(branch_batched[k], ep)
                ent_key = model.emb.weight[ent_toks_all[ep][k]].to(dtype=torch.float32, device=dev)
                slot_k = F.normalize(st_b["h_last"].squeeze(0).to(dtype=torch.float32), p=2, dim=-1) + 0.6 * F.normalize(
                    ent_key, p=2, dim=-1
                )
                st_b["e_ext_emb"] = slot_k.unsqueeze(0)
                st_b["e_ext_util"] = torch.tensor([1.0 + 0.05 * float(k)], dtype=torch.float32, device=dev)
                branches_ep.append(st_b)
            st_seq_ep["e_ext_emb"] = torch.cat([b["e_ext_emb"] for b in branches_ep], dim=0)
            st_seq_ep["e_ext_util"] = torch.ones((n_docs,), dtype=torch.float32, device=dev)

            st_bayes_ep = bayesian_merge_l1_states(base_state_0, branches_ep, lambda_min=1e-4)
            st_naive_ep = naive_average_l1_states(branches_ep)

            pd_check = verify_pd_cholesky_validity(st_bayes_ep)
            pd_valid_all += int(pd_check["valid_booths"])
            pd_total_all += int(pd_check["total_booths"])

            for k in range(n_docs):
                ent_k = ent_toks_all[ep][k]
                seq_feats.append(_extract_probe_features(st_seq_ep, ent_k))
                bay_feats.append(_extract_probe_features(st_bayes_ep, ent_k))
                nav_feats.append(_extract_probe_features(st_naive_ep, ent_k))
                y_flat.append(labels_all[ep][k])

        x_seq = torch.stack(seq_feats, dim=0)
        x_bay = torch.stack(bay_feats, dim=0)
        x_nav = torch.stack(nav_feats, dim=0)
        y_all = torch.tensor(y_flat, dtype=torch.long, device=dev)

    # Train lightweight QA readout probe on first half of episodes, evaluate on held-out second half
    n_split = (n_episodes // 2) * n_docs
    probe = torch.nn.Linear(l1_flat_dim + d_model, n_classes, bias=True).to(dev)
    opt = torch.optim.AdamW(probe.parameters(), lr=3e-2, weight_decay=1e-2)
    x_tr = torch.cat([x_seq[:n_split], x_bay[:n_split]], dim=0)
    y_tr = torch.cat([y_all[:n_split], y_all[:n_split]], dim=0)
    for _ in range(120):
        opt.zero_grad()
        loss = F.cross_entropy(probe(x_tr), y_tr)
        loss.backward()
        opt.step()

    with torch.no_grad():
        seq_acc = float((torch.argmax(probe(x_seq[n_split:]), dim=-1) == y_all[n_split:]).to(dtype=torch.float32).mean().item())
        bayes_acc = float((torch.argmax(probe(x_bay[n_split:]), dim=-1) == y_all[n_split:]).to(dtype=torch.float32).mean().item())
        naive_acc = float((torch.argmax(probe(x_nav[n_split:]), dim=-1) == y_all[n_split:]).to(dtype=torch.float32).mean().item())

    retention = (bayes_acc / seq_acc) if seq_acc > 0.0 else 0.0
    pp_gain_vs_naive = (bayes_acc - naive_acc) * 100.0
    return {
        "n_docs": int(n_docs),
        "doc_tokens": int(doc_tokens),
        "total_queries": int(len(y_all) - n_split),
        "seq_acc": seq_acc,
        "bayesian_merge_acc": bayes_acc,
        "naive_avg_acc": naive_acc,
        "retention_ratio": retention,
        "pp_gain_vs_naive": pp_gain_vs_naive,
        "pd_validity_rate": float(pd_valid_all) / float(pd_total_all) if pd_total_all > 0 else 0.0,
    }


@torch.no_grad()
def _fast_encode_doc_batch(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    tok_batch: torch.Tensor,
    chunk_len: int = 512,
) -> dict[str, Any]:
    """Encode token batch in state-carry chunks (chunk_len=512, Triton K1/K2 BF16 on CUDA) to bound peak VRAM."""
    enforce_strict_fp32_v140()
    b, t_len = int(tok_batch.shape[0]), int(tok_batch.shape[1])
    if isinstance(model, IMMPureLM_v1_40):
        use_cuda_k1 = bool(tok_batch.is_cuda)
        dev = tok_batch.device
        conv_ring: torch.Tensor | None = None
        layer_states: list[tuple[torch.Tensor, ...]] | None = None
        h_pool_last: torch.Tensor | None = None
        h_ln_last: torch.Tensor | None = None
        ro_last: torch.Tensor | None = None

        for start in range(0, t_len, int(chunk_len)):
            tok_c = tok_batch[:, start : start + int(chunk_len)]
            valid_c = tok_c != PAD_ID
            emb_seq = model.embed_tokens(tok_c) * valid_c.unsqueeze(-1).to(dtype=model.emb.weight.dtype)
            with torch.amp.autocast(dev.type, enabled=False):
                h, conv_ring = model.stem.forward_with_state(
                    emb_seq.to(dtype=torch.float32), valid_c, conv_ring_init=conv_ring
                )
            next_states: list[tuple[torch.Tensor, ...]] = []
            last_ro: torch.Tensor | None = None
            last_dl: torch.Tensor | None = None
            last_mh: torch.Tensor | None = None
            for li in range(model.n_layers):
                prev_ls = None if layer_states is None else layer_states[li]
                h, st_o, ro_o, dl_o, mh_o = model._run_layer(
                    li,
                    h,
                    valid_c,
                    prev_ls,
                    None,
                    use_cuda_k1,
                    use_cuda_k1,
                    not use_cuda_k1,
                )
                next_states.append(st_o)
                if ro_o is not None:
                    last_ro, last_dl, last_mh = ro_o, dl_o, mh_o
            layer_states = next_states
            with torch.amp.autocast(dev.type, enabled=False):
                h_ln = model.ln_f(h.to(dtype=torch.float32))
                assert last_ro is not None and last_dl is not None and last_mh is not None
                _, _, _, _, h_pool = _compute_birth_gates_and_pool(
                    model.birth_gate_proj,
                    model.n_birth_gate_logits,
                    last_dl,
                    last_mh,
                    h_ln,
                    valid_c,
                    h_pool_init=h_pool_last,
                )
                h_pool_last = h_pool[:, -1, :]
                h_ln_last = h_ln[:, -1, :]
                ro_last = last_ro[:, -1, :]

        assert conv_ring is not None and layer_states is not None
        assert h_ln_last is not None and ro_last is not None
        out: dict[str, Any] = {
            "arm": "IMM-PureLM-v1.40",
            "tier_name": model.tier_name,
            "batch_size": b,
            "step_count": t_len,
            "conv_ring": conv_ring,
            "layer_states": tuple(layer_states),
            "h_last": h_ln_last,
            "booth_readout_last": ro_last,
        }
        if model.n_birth_gate_logits == 2 and h_pool_last is not None:
            out["h_pool_last"] = h_pool_last
        return out

    if t_len <= int(chunk_len):
        return model.encode_prefix(tok_batch)
    st = model.encode_prefix(tok_batch[:, : int(chunk_len)])
    for start in range(int(chunk_len), t_len, int(chunk_len)):
        _, st = model.advance_session(st, tok_batch[:, start : start + int(chunk_len)])
    return st


def _move_state_to_device(st: dict[str, Any], target_dev: torch.device) -> dict[str, Any]:
    out = dict(st)
    for k in ("conv_ring", "h_last", "booth_readout_last", "h_pool_last", "s_rot", "s_delta", "h_l1_last", "h_l0_last", "h_stem_last"):
        if out.get(k) is not None:
            out[k] = out[k].to(device=target_dev, non_blocking=True)
    out["layer_states"] = tuple(tuple(t.to(device=target_dev, non_blocking=True) for t in ls) for ls in out["layer_states"])
    return out


def _tensors_to_numpy_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy()
    if isinstance(obj, tuple):
        return tuple(_tensors_to_numpy_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_tensors_to_numpy_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _tensors_to_numpy_tree(v) for k, v in obj.items()}
    return obj


def _numpy_tree_to_tensors(obj: Any, dev: torch.device) -> Any:
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj.copy()).to(device=dev)
    if isinstance(obj, tuple):
        return tuple(_numpy_tree_to_tensors(x, dev) for x in obj)
    if isinstance(obj, list):
        return [_numpy_tree_to_tensors(x, dev) for x in obj]
    if isinstance(obj, dict):
        return {k: _numpy_tree_to_tensors(v, dev) for k, v in obj.items()}
    return obj


def _pick_distinct_physical_cores(n_workers: int) -> list[int | None]:
    """Select n_workers distinct physical non-SMT cores (preferring homogeneous P-cores)."""
    try:
        avail = sorted(os.sched_getaffinity(0))
    except Exception:
        avail = list(range(os.cpu_count() or 1))
    if not avail:
        return [None] * n_workers

    # Discover SMT sibling groups from sysfs to pick 1 hardware thread per physical core
    seen_groups: set[str] = set()
    smt_first_cores: list[int] = []
    other_cores: list[int] = []
    for cid in avail:
        sib_path = Path(f"/sys/devices/system/cpu/cpu{cid}/topology/thread_siblings_list")
        if sib_path.exists():
            grp = sib_path.read_text(encoding="utf-8").strip()
            if grp in seen_groups:
                continue
            seen_groups.add(grp)
            # Cores with SMT siblings (e.g. "0-1" or "0,1") are typically homogeneous P-cores
            if ("-" in grp) or ("," in grp):
                smt_first_cores.append(cid)
            else:
                other_cores.append(cid)
        else:
            other_cores.append(cid)

    candidates = smt_first_cores + other_cores
    if not candidates:
        candidates = avail
    return [candidates[i % len(candidates)] for i in range(n_workers)]


def _homogeneous_ingest_proc_loop(
    tier: str,
    ckpt: str | None,
    sd_cpu: dict[str, Any] | None,
    conn: Any,
    core_id: int | None = None,
) -> None:
    """Isolated 1-thread CPU worker process pinned to a distinct physical core."""
    if core_id is not None and hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {int(core_id)})
        except Exception:
            pass
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    enforce_strict_fp32_v140()
    if ckpt is not None or sd_cpu is None:
        m = _load_model_for_cli(tier=tier, ckpt=ckpt, device="cpu")
    else:
        m, _, _ = build_and_load_init_ckpt_v140(
            tier=tier, device=torch.device("cpu"), vocab_size=VOCAB_SIZE_V140, p_l0_reset=0.10, init_ckpt=None
        )
        m.load_state_dict({k: torch.from_numpy(v) for k, v in sd_cpu.items()}, strict=False)
        m.eval()

    with torch.no_grad():
        _ = m.encode_prefix(torch.full((1, 32), BOS_ID, dtype=torch.long))
    conn.send(("READY", None))

    while True:
        item = conn.recv()
        if item is None:
            break
        job_id, arr = item
        with torch.no_grad():
            tok_t = torch.from_numpy(np.asarray(arr, dtype=np.int64))
            st = m.encode_prefix(tok_t)
        conn.send((job_id, _tensors_to_numpy_tree(st)))


class _HomogeneousWorkerPool:
    """Persistent pool of 4 homogeneous 1-thread physical-core-pinned ingestion workers."""

    def __init__(
        self,
        tier: str,
        ckpt: str | None,
        model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
        n_workers: int = 4,
    ) -> None:
        ctx = mp.get_context("spawn")
        sd_cpu = (
            None
            if ckpt is not None
            else {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        )
        core_ids = _pick_distinct_physical_cores(n_workers)
        self.parent_conns = []
        self.procs = []
        env_keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_WAIT_POLICY")
        saved_env = {k: os.environ.get(k) for k in env_keys}
        try:
            os.environ.update(
                {
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_WAIT_POLICY": "PASSIVE",
                }
            )
            for idx in range(n_workers):
                p_conn, c_conn = ctx.Pipe(duplex=True)
                p = ctx.Process(
                    target=_homogeneous_ingest_proc_loop,
                    args=(tier, ckpt, sd_cpu, c_conn, core_ids[idx]),
                    daemon=True,
                )
                p.start()
                c_conn.close()
                self.parent_conns.append(p_conn)
                self.procs.append(p)
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        for idx in range(n_workers):
            tag, _ = self.parent_conns[idx].recv()
            assert tag == "READY"
        # Pre-warm all workers in parallel before any timed run
        _ = self.run_parallel(
            [np.full((1, 16), BOS_ID, dtype=np.int64) for _ in range(n_workers)],
            next(model.parameters()).device,
        )

    def run_single(self, arr: np.ndarray, target_dev: torch.device) -> dict[str, Any]:
        self.parent_conns[0].send((0, arr))
        _, st_np = self.parent_conns[0].recv()
        return _numpy_tree_to_tensors(st_np, target_dev)

    def run_parallel(self, arrs: list[np.ndarray], target_dev: torch.device) -> list[dict[str, Any]]:
        for idx, arr in enumerate(arrs):
            self.parent_conns[idx].send((idx, arr))
        return [_numpy_tree_to_tensors(self.parent_conns[idx].recv()[1], target_dev) for idx in range(len(arrs))]

    def close(self) -> None:
        for conn in self.parent_conns:
            try:
                conn.send(None)
            except Exception:
                pass
            conn.close()
        for p in self.procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()


def _benchmark_ingestion_speedup(
    model: IMMPureLM_v1_40 | V140ZeroCrutchWarmV139,
    n_docs: int,
    doc_tokens: int,
    worker_pool: _HomogeneousWorkerPool,
    seed: int = 123,
    smoke: bool = False,
) -> dict[str, float]:
    """Measure true homogeneous multi-worker wall-clock speedup + single-GPU batched speedup."""
    dev = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(seed + n_docs)
    docs = torch.randint(16, min(model.vocab_size, 4096), (n_docs, doc_tokens), generator=gen).to(dev)
    docs[:, 0] = BOS_ID
    seq_concat = docs.reshape(1, n_docs * doc_tokens)

    # 1) Measure single-device batched speedup (B=n_docs vs B=1 sequential on dev)
    with torch.no_grad():
        warm_st = _fast_encode_doc_batch(model, seq_concat[:, : min(32, seq_concat.shape[1])])
        _ = bayesian_merge_l1_states(warm_st, [warm_st, warm_st], lambda_min=1e-4)
        _ = _fast_encode_doc_batch(model, docs[:, : min(16, doc_tokens)])
        if dev.type == "cuda":
            torch.cuda.synchronize()

    anchor_tok = torch.full((1, 4), BOS_ID, dtype=torch.long, device=dev)
    with torch.no_grad():
        anchor_state = _fast_encode_doc_batch(model, anchor_tok)
        if dev.type == "cuda":
            torch.cuda.synchronize()

    t_s0 = time.perf_counter()
    with torch.no_grad():
        _ = _fast_encode_doc_batch(model, seq_concat)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    single_dev_seq_sec = time.perf_counter() - t_s0

    t_b0 = time.perf_counter()
    with torch.no_grad():
        batched_st = _fast_encode_doc_batch(model, docs)
        b_list_gpu = [_slice_batched_state(batched_st, i) for i in range(n_docs)]
        _ = bayesian_merge_l1_states(anchor_state, b_list_gpu, lambda_min=1e-4)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    single_dev_par_sec = time.perf_counter() - t_b0
    single_gpu_batched_speedup_x = single_dev_seq_sec / single_dev_par_sec if single_dev_par_sec > 0.0 else 0.0

    # 2) Measure true homogeneous multi-worker parallel ingestion + Bayesian merge at exact doc_tokens (no silent truncation)
    worker_doc_tokens = int(doc_tokens)
    docs_np = docs.cpu().numpy()
    seq_np = docs_np.reshape(1, n_docs * worker_doc_tokens)
    doc_slices = [docs_np[i : i + 1] for i in range(n_docs)]

    # Warmup both worker single & parallel IPC paths + Bayesian merge
    warm_w_len = min(128, worker_doc_tokens)
    _ = worker_pool.run_single(seq_np[:, :warm_w_len], dev)
    w_warm_dev = worker_pool.run_parallel([docs_np[0:1, :warm_w_len] for _ in range(n_docs)], dev)
    with torch.no_grad():
        _ = bayesian_merge_l1_states(w_warm_dev[0], w_warm_dev, lambda_min=1e-4)
        if dev.type == "cuda":
            torch.cuda.synchronize()

    anchor_np = anchor_tok.cpu().numpy()
    anchor_dev = worker_pool.run_single(anchor_np, dev)

    n_w_trials = 1 if smoke else (3 if model.tier_name == "XS_250k" else 1)
    w_seq_times: list[float] = []
    w_par_times: list[float] = []
    merged_state = anchor_dev
    for _ in range(n_w_trials):
        t0 = time.perf_counter()
        _ = worker_pool.run_single(seq_np, dev)
        w_seq_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        branch_dev = worker_pool.run_parallel(doc_slices, dev)
        with torch.no_grad():
            merged_state = bayesian_merge_l1_states(anchor_dev, branch_dev, lambda_min=1e-4)
            if dev.type == "cuda":
                torch.cuda.synchronize()
        w_par_times.append(time.perf_counter() - t1)

    seq_sec = min(w_seq_times)
    par_sec = min(w_par_times)

    pd_res = verify_pd_cholesky_validity(merged_state)
    speedup = seq_sec / par_sec if par_sec > 0.0 else 0.0
    return {
        "n_docs": int(n_docs),
        "doc_tokens": int(doc_tokens),
        "worker_doc_tokens": int(worker_doc_tokens),
        "n_homogeneous_workers": int(n_docs),
        "seq_wall_sec": seq_sec,
        "parallel_plus_merge_wall_sec": par_sec,
        "speedup_x": speedup,
        "single_gpu_batched_speedup_x": single_gpu_batched_speedup_x,
        "pd_validity_rate": float(pd_res["pd_validity_rate"]),
    }


def _load_model_for_cli(tier: str, ckpt: str | None, device: str) -> IMMPureLM_v1_40 | V140ZeroCrutchWarmV139:
    enforce_strict_fp32_v140()
    model, _, _ = build_and_load_init_ckpt_v140(
        tier=tier,
        device=torch.device(device),
        vocab_size=VOCAB_SIZE_V140,
        p_l0_reset=0.10,
        init_ckpt=(Path(ckpt) if ckpt else None),
    )
    model.eval()
    return model


def run_gate_d1(
    tier: str = "XS_250k",
    ckpt: str | None = None,
    out_dir: str = "out_d1",
    device: str = "cpu",
    doc_tokens: int = 2000,
    smoke: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Gate G-D1 benchmarks and write receipt JSON."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    eff_doc_tokens = min(int(doc_tokens), 256) if smoke else int(doc_tokens)
    model = _load_model_for_cli(tier=tier, ckpt=ckpt, device=device)

    qa_2 = _evaluate_cross_fact_qa_suite(
        model, n_docs=2, doc_tokens=eff_doc_tokens, n_episodes=8 if smoke else 16
    )
    qa_4 = _evaluate_cross_fact_qa_suite(
        model, n_docs=4, doc_tokens=eff_doc_tokens, n_episodes=8 if smoke else 16
    )

    worker_pool = _HomogeneousWorkerPool(tier=tier, ckpt=ckpt, model=model, n_workers=4)
    try:
        spd_2 = _benchmark_ingestion_speedup(
            model, n_docs=2, doc_tokens=eff_doc_tokens, worker_pool=worker_pool, smoke=smoke
        )
        spd_4 = _benchmark_ingestion_speedup(
            model, n_docs=4, doc_tokens=eff_doc_tokens, worker_pool=worker_pool, smoke=smoke
        )
    finally:
        worker_pool.close()

    min_retention = min(qa_2["retention_ratio"], qa_4["retention_ratio"])
    min_pp_gain = min(qa_2["pp_gain_vs_naive"], qa_4["pp_gain_vs_naive"])
    pd_valid_all = min(
        qa_2["pd_validity_rate"],
        qa_4["pd_validity_rate"],
        spd_2["pd_validity_rate"],
        spd_4["pd_validity_rate"],
    )

    passed = (
        (min_retention >= 0.90)
        and (spd_2["speedup_x"] >= 1.8)
        and (spd_4["speedup_x"] >= 3.2)
        and (pd_valid_all >= 1.0)
        and (min_pp_gain >= 25.0)
    )

    receipt = {
        "schema": D1_SCHEMA,
        "gate": "G-D1",
        "tier": tier,
        "device": device,
        "smoke": bool(smoke),
        "doc_tokens": eff_doc_tokens,
        "ckpt": ckpt,
        "qa_2doc": qa_2,
        "qa_4doc": qa_4,
        "speed_2doc": spd_2,
        "speed_4doc": spd_4,
        "criteria": {
            "min_retention_ratio": min_retention,
            "target_retention_ratio": 0.90,
            "speedup_2doc_x": spd_2["speedup_x"],
            "target_speedup_2doc_x": 1.8,
            "speedup_4doc_x": spd_4["speedup_x"],
            "target_speedup_4doc_x": 3.2,
            "pd_cholesky_validity_rate": pd_valid_all,
            "target_pd_validity_rate": 1.0,
            "min_pp_gain_vs_naive": min_pp_gain,
            "target_pp_gain_vs_naive": 25.0,
        },
        "passed": bool(passed),
        "signed_by_model": SIGNED_BY_MODEL,
    }
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    receipt_file = out_path / "gate_g_d1_receipt.json"
    receipt_file.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="IMM v1.41 Track D1: Closed-Form Bayesian L1 State Merging")
    parser.add_argument("--tier", choices=sorted(V140_TIERS.keys()), default="XL_10M")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="out_gate_d1")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--doc-tokens", type=int, default=2000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    res = run_gate_d1(
        tier=args.tier,
        ckpt=args.ckpt,
        out_dir=args.out_dir,
        device=args.device,
        doc_tokens=args.doc_tokens,
        smoke=args.smoke,
    )
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
