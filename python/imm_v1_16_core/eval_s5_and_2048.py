"""Stage 1.16:3 (Active S5 BALD/EIG & Guess-Who Mode Elimination) and 1.16:4 (2A T=32..2048 & 2B H=4..32 Zero-Retrain)."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import inspect
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.models import CausalTFRoPEFairModel, GatedDeltaNetFairModel
from imm_v1_11_1_stress.stats_utils import (
    bayescal_dir_logits,
    compute_ece_15,
    device_report,
    fit_temperature_on_val,
    nll_acc_from_logits,
    seed_all,
    set_device,
)
from imm_v1_11_1_stress.worlds_stress import VOCAB_SIZE, build_stress_suite, prepare_stress_inputs
from imm_v1_14_native.active_s5 import (
    A_CAND,
    S5_BUDGETS,
    _append_terminal_obs_and_s2,
    _fit_train_marginals,
    _mask_clauses_via_worlds,
    _render_batch_clauses,
    _run_seq_entropy_arm,
    _run_zero_param_arm,
    _surface_handles_from_s2,
    build_s5_splits,
)
from imm_v1_15_diagnostics.ceiling_1_15_1 import causal_bayes_s1, causal_bayes_s3, eval_bayes_s5_ceiling
from imm_v1_15_diagnostics.horizon_1_15_2 import (
    _build_2a_split,
    _build_2b_split,
    _chunked_seq_forward,
    _zero_param_preds,
)
from imm_v1_15_diagnostics.runner_1_15 import _freeze_eval, _train_zero_param_lps
from imm_v1_16_core.cabinets_1_16 import calibrate_qout_v116, run_o1_cabinet_1_16
from imm_v1_16_core.models_1_16 import ARMS_1_16, build_arm_model, load_g0_model

MODE_ARMS_1_16: tuple[str, ...] = ("G2", "G5", "G6")
RICCATI_ARMS_1_16: tuple[str, ...] = ("G3", "G5", "G6")


def _resolve_device(req_str: str) -> torch.device:
    req = torch.device(str(req_str))
    if req.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        if int(req.index or 0) >= torch.cuda.device_count():
            req = torch.device("cuda:0")
    return set_device(req)


def _call_build_arm_model(arm_name: str, gates: dict[str, Any]) -> torch.nn.Module:
    sig = inspect.signature(build_arm_model)
    params = list(sig.parameters.keys())
    if len(params) == 2:
        return build_arm_model(arm_name, gates)
    if len(params) == 3 and "vocab" in params[1].lower():
        return build_arm_model(arm_name, VOCAB_SIZE, gates)
    return build_arm_model(arm_name=arm_name, gates=gates)


def _call_load_g0_model(gates: dict[str, Any], seed: int, repeat: bool, device: torch.device) -> torch.nn.Module:
    sig = inspect.signature(load_g0_model)
    kwargs: dict[str, Any] = {}
    for pname in sig.parameters:
        pl = pname.lower()
        if "gate" in pl:
            kwargs[pname] = gates
        elif pl == "seed":
            kwargs[pname] = int(seed)
        elif pl == "repeat":
            kwargs[pname] = bool(repeat)
        elif "dev" in pl:
            kwargs[pname] = device
    return load_g0_model(**kwargs)


def _call_calibrate_qout(model: torch.nn.Module, arm_name: str, val_s1_in: dict[str, Any], gates: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(calibrate_qout_v116)
    kwargs: dict[str, Any] = {}
    for pname in sig.parameters:
        pl = pname.lower()
        if "mod" in pl:
            kwargs[pname] = model
        elif "arm" in pl:
            kwargs[pname] = arm_name
        elif "val" in pl or "in" in pl:
            kwargs[pname] = val_s1_in
        elif "gate" in pl:
            kwargs[pname] = gates
    return calibrate_qout_v116(**kwargs)


def _cabinet_cfg_for_arm(arm_name: str, gates: dict[str, Any]) -> dict[str, Any]:
    return {
        "arm_name": str(arm_name),
        "gamma": float(gates.get("gamma_prior", 0.3)),
        "damping": float(gates.get("damping", 0.02)),
        "n_iters": int(gates.get("iekf_iters", 3)),
        "k_cab": int(gates.get("k_cab", 8)),
    }


def _extract_state_dict(ck_obj: Any) -> dict[str, Any]:
    if isinstance(ck_obj, dict) and "state_dict" in ck_obj:
        return ck_obj["state_dict"]
    return ck_obj


def _load_cached_models(
    seed: int,
    repeat: bool,
    gates: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, torch.nn.Module], torch.nn.Module, torch.nn.Module]:
    ckpt_name = f"seed_{int(seed)}_repeat.pt" if repeat else f"seed_{int(seed)}.pt"
    v116_path = Path(gates["v116_ckpt_dir"]) / ckpt_name
    v114_path = Path(gates["v114_ckpt_dir"]) / ckpt_name
    if not v116_path.exists():
        raise FileNotFoundError(f"Missing v1.16 checkpoint: {v116_path}")
    if not v114_path.exists():
        raise FileNotFoundError(f"Missing v1.14 baseline checkpoint: {v114_path}")

    ck16 = torch.load(v116_path, map_location="cpu", weights_only=False)
    ck14 = torch.load(v114_path, map_location="cpu", weights_only=False)
    arm_ckpts = ck16.get("arms", ck16)

    models: dict[str, torch.nn.Module] = {}
    for arm in ARMS_1_16:
        if arm == "G0":
            mod = _call_load_g0_model(gates, seed, repeat, device)
        else:
            mod = _call_build_arm_model(arm, gates)
            if arm not in arm_ckpts:
                raise KeyError(f"Arm {arm} missing from {v116_path}")
            mod.load_state_dict(_extract_state_dict(arm_ckpts[arm]))
        models[arm] = _freeze_eval(mod.to(device))

    dn_model = GatedDeltaNetFairModel(VOCAB_SIZE, ff_trunk=168, ff_dn=74)
    dn_model.load_state_dict(_extract_state_dict(ck14["GatedDeltaNet-Fair"]))
    dn_model = _freeze_eval(dn_model.to(device))

    tf_model = CausalTFRoPEFairModel(VOCAB_SIZE, ff_trunk=168, ff_tf=78)
    tf_model.load_state_dict(_extract_state_dict(ck14["CausalTF-RoPE-Fair"]))
    tf_model = _freeze_eval(tf_model.to(device))
    return models, dn_model, tf_model


def compute_s5_subslice_metrics(
    logits: np.ndarray,
    targets: np.ndarray,
    eval_mask: np.ndarray,
    law_gt: np.ndarray,
) -> dict[str, Any]:
    """Post-prediction S5 metric reporter strictly isolated from active policies and cabinets."""
    law = np.asarray(law_gt, dtype=np.int64)
    all_m = nll_acc_from_logits(logits, targets, mask=eval_mask)
    all_m["ece"] = compute_ece_15(logits[eval_mask], targets[eval_mask])
    return {
        "all": all_m,
        "abelian": nll_acc_from_logits(logits, targets, mask=eval_mask & (law == 0)[:, None]),
        "swap_shift": nll_acc_from_logits(logits, targets, mask=eval_mask & (law == 1)[:, None]),
        "irreversible": nll_acc_from_logits(logits, targets, mask=eval_mask & (law == 2)[:, None]),
    }


def _get_posthoc_law_gt(s5_split: dict[str, Any]) -> np.ndarray:
    return np.asarray(s5_split["session2_split"].meta["law_gt"], dtype=np.int64)


def _report_s5_split_metrics(
    sp: dict[str, Any],
    logits: np.ndarray,
    targets: np.ndarray,
    eval_mask: np.ndarray,
) -> dict[str, Any]:
    return compute_s5_subslice_metrics(logits, targets, eval_mask, _get_posthoc_law_gt(sp))


def _shannon_entropy_np(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    mx = np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(logits - mx)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _compute_probe_eig_scores(out: dict[str, Any], arm_name: str, n_batch: int, n_cand: int) -> np.ndarray:
    """Compute BALD EIG (H(E_w[p_m]) - E_w[H(p_m)]) when per-mode outputs exist, else predictive entropy H(p_cal)."""
    lg_last = np.asarray(out["logits"], dtype=np.float64)[:, -1, :]  # [N*C, 8]
    if arm_name in MODE_ARMS_1_16:
        mode_w = out.get("mode_weights")
        mode_lg = out.get("mode_logits")
        mode_p = out.get("mode_probs")
        if mode_w is not None and (mode_lg is not None or mode_p is not None):
            w_arr = np.asarray(mode_w, dtype=np.float64)
            if w_arr.ndim == 3:  # [N*C, T, M] -> slice last step
                w_arr = w_arr[:, -1, :]
            w_arr = w_arr / np.clip(w_arr.sum(axis=-1, keepdims=True), 1e-12, None)
            if mode_p is not None:
                p_m = np.asarray(mode_p, dtype=np.float64)
                if p_m.ndim == 4:  # [N*C, T, M, 8]
                    p_m = p_m[:, -1, :, :]
            else:
                lg_m = np.asarray(mode_lg, dtype=np.float64)
                if lg_m.ndim == 4:
                    lg_m = lg_m[:, -1, :, :]
                p_m = _softmax_np(lg_m)
            p_mix = np.sum(w_arr[:, :, None] * p_m, axis=1)
            h_mix = _shannon_entropy_np(p_mix)
            eh_m = np.sum(w_arr * _shannon_entropy_np(p_m), axis=1)
            return np.maximum(h_mix - eh_m, 0.0).reshape(n_batch, n_cand)

    p_cal = _softmax_np(lg_last)
    return _shannon_entropy_np(p_cal).reshape(n_batch, n_cand)


@torch.no_grad()
def _rollout_s5_cabinet_passive(
    model: torch.nn.Module,
    arm_name: str,
    qout_stats: dict[str, Any],
    cfg: dict[str, Any],
    gates: dict[str, Any],
    sp: dict[str, Any],
    s2_tokens_locked: torch.Tensor,
    budget: int,
    seed: int,
) -> tuple[dict[str, Any], torch.Tensor]:
    dev = s2_tokens_locked.device
    h_tokens = _surface_handles_from_s2(s2_tokens_locked.detach().cpu().numpy())
    n = s2_tokens_locked.shape[0]
    rng = np.random.default_rng(int(seed) * 197 + int(budget) * 31 + 3)

    s1_clauses = []
    s_cur = sp["s1_init_states"].copy()
    for b in range(budget):
        a_idx = rng.integers(0, len(A_CAND), size=(n,))
        a_chosen = np.asarray([A_CAND[int(i)] for i in a_idx], dtype=np.int64)
        c_tok = _render_batch_clauses(
            h_tokens, s_cur, a_chosen, sp["s1_tpls"][:, b], sp["s1_m1"][:, b], sp["s1_m2"][:, b], dev
        )
        s1_clauses.append(c_tok)
        s_cur = sp["sim"].step(s_cur, a_chosen)

    s1_prefix = torch.cat(s1_clauses, dim=1) if s1_clauses else torch.zeros((n, 0, 16), dtype=torch.long, device=dev)
    full_tok, full_rm = _append_terminal_obs_and_s2(
        s1_prefix, h_tokens, s_cur, sp["s1_tpls"][:, budget], sp["s1_m1"][:, budget], sp["s1_m2"][:, budget], s2_tokens_locked
    )
    out = run_o1_cabinet_1_16(
        model, full_tok, full_rm, qout_stats, cfg, arm_name, gates,
        return_mode_entropy=(arm_name in MODE_ARMS_1_16),
        check_spd_steps=True,
    )
    out["logits_s2"] = np.asarray(out["logits"], dtype=np.float64)[:, budget + 1 :, :]
    return out, s2_tokens_locked


@torch.no_grad()
def _rollout_s5_cabinet_active_eig(
    model: torch.nn.Module,
    arm_name: str,
    qout_stats: dict[str, Any],
    cfg: dict[str, Any],
    gates: dict[str, Any],
    sp: dict[str, Any],
    s2_tokens_locked: torch.Tensor,
    budgets: tuple[int, ...],
) -> tuple[dict[int, dict[str, Any]], dict[int, float], torch.Tensor]:
    """Single greedy rollout up to max(budgets) evaluating all A_CAND in batch per probe step."""
    dev = s2_tokens_locked.device
    h_tokens = _surface_handles_from_s2(s2_tokens_locked.detach().cpu().numpy())
    n = s2_tokens_locked.shape[0]
    n_cand = len(A_CAND)
    max_b = max(budgets)
    budget_set = set(budgets)

    s1_clauses: list[torch.Tensor] = []
    s_cur = sp["s1_init_states"].copy()
    prefix_snaps: dict[int, tuple[torch.Tensor, np.ndarray]] = {}

    for p in range(max_b):
        s1_pref = torch.cat(s1_clauses, dim=1) if s1_clauses else torch.zeros((n, 0, 16), dtype=torch.long, device=dev)
        cand_toks = [
            _render_batch_clauses(
                h_tokens, s_cur, np.full((n,), a_val, dtype=np.int64),
                sp["s1_tpls"][:, p], sp["s1_m1"][:, p], sp["s1_m2"][:, p], dev,
            )
            for a_val in A_CAND
        ]
        # Stack [N, n_cand, 1, 16] -> [N * n_cand, p+1, 16]
        cand_stack = torch.stack(cand_toks, dim=1).reshape(n * n_cand, 1, 16)
        pref_rep = s1_pref.unsqueeze(1).expand(n, n_cand, p, 16).reshape(n * n_cand, p, 16)
        seq_cand = torch.cat([pref_rep, cand_stack], dim=1)
        rm_cand = torch.zeros((n * n_cand, p + 1), dtype=torch.bool, device=dev)
        rm_cand[:, 0] = True

        out_cand = run_o1_cabinet_1_16(
            model, seq_cand, rm_cand, qout_stats, cfg, arm_name, gates,
            return_mode_entropy=False,
            check_spd_steps=False,
        )
        scores = _compute_probe_eig_scores(out_cand, arm_name, n, n_cand)
        chosen_idx = np.argmax(scores, axis=-1)  # [N]
        a_chosen = np.asarray([A_CAND[int(i)] for i in chosen_idx], dtype=np.int64)
        chosen_tok = torch.stack([cand_toks[int(chosen_idx[bi])][bi] for bi in range(n)], dim=0)
        s1_clauses.append(chosen_tok)
        s_cur = sp["sim"].step(s_cur, a_chosen)
        if (p + 1) in budget_set:
            prefix_snaps[p + 1] = (torch.cat(s1_clauses, dim=1), s_cur.copy())

    results_by_b: dict[int, dict[str, Any]] = {}
    mode_entropy_by_b: dict[int, float] = {}
    if arm_name in MODE_ARMS_1_16:
        mode_entropy_by_b[0] = float(math.log(8.0))  # 2.0794 nats uniform prior before probes

    for b in budgets:
        s1_pref_b, s_end_b = prefix_snaps[b]
        full_tok, full_rm = _append_terminal_obs_and_s2(
            s1_pref_b, h_tokens, s_end_b, sp["s1_tpls"][:, b], sp["s1_m1"][:, b], sp["s1_m2"][:, b], s2_tokens_locked
        )
        out_b = run_o1_cabinet_1_16(
            model, full_tok, full_rm, qout_stats, cfg, arm_name, gates,
            return_mode_entropy=(arm_name in MODE_ARMS_1_16),
            check_spd_steps=True,
        )
        out_b["logits_s2"] = np.asarray(out_b["logits"], dtype=np.float64)[:, b + 1 :, :]
        results_by_b[b] = out_b

        if arm_name in MODE_ARMS_1_16:
            # Measure mode entropy strictly on Session-1 probe stream (+ terminal OBS) before Session 2
            s1_only_tok = full_tok[:, : b + 1, :]
            s1_only_rm = full_rm[:, : b + 1]
            out_s1 = run_o1_cabinet_1_16(
                model, s1_only_tok, s1_only_rm, qout_stats, cfg, arm_name, gates,
                return_mode_entropy=True,
                check_spd_steps=False,
            )
            if out_s1.get("mode_weights") is not None:
                w_end = np.asarray(out_s1["mode_weights"], dtype=np.float64)
                mode_entropy_by_b[b] = float(np.mean(_shannon_entropy_np(w_end)))
            else:
                mode_entropy_by_b[b] = float(out_s1.get("mode_entropy_mean", out_b.get("mode_entropy_mean", 0.0)))

    return results_by_b, mode_entropy_by_b, s2_tokens_locked


def _check_s5_causality_and_scramble(
    models: dict[str, torch.nn.Module],
    qout_by_arm: dict[str, dict[str, Any]],
    cfg_by_arm: dict[str, dict[str, Any]],
    gates: dict[str, Any],
    sp: dict[str, Any],
    device: torch.device,
) -> float:
    """Verify Session-2 future perturbation never affects earlier steps (future_peek_max <= 1e-5)."""
    s2_in = prepare_stress_inputs(sp["session2_split"], device)
    sub_n = min(16, s2_in["stream_tokens"].shape[0])
    s2_sub = s2_in["stream_tokens"][:sub_n]
    s2_pert = s2_sub.clone()
    t_probe = 4
    s2_pert[:, t_probe, :] = 0  # PAD perturbation strictly inside valid vocab

    h_tokens = _surface_handles_from_s2(s2_sub.cpu().numpy())
    s_cur = sp["s1_init_states"][:sub_n].copy()
    s1_c = []
    budget = 3
    for b in range(budget):
        acts = np.full((sub_n,), A_CAND[b % len(A_CAND)], dtype=np.int64)
        s1_c.append(_render_batch_clauses(h_tokens, s_cur, acts, sp["s1_tpls"][:sub_n, b], sp["s1_m1"][:sub_n, b], sp["s1_m2"][:sub_n, b], device))
        s_cur = np.asarray([int((s + 1) % 8) for s in s_cur], dtype=np.int64)  # synthetic blind state feed for stream shape
    s1_pref = torch.cat(s1_c, dim=1)
    f_ref, rm_ref = _append_terminal_obs_and_s2(
        s1_pref, h_tokens, s_cur, sp["s1_tpls"][:sub_n, budget], sp["s1_m1"][:sub_n, budget], sp["s1_m2"][:sub_n, budget], s2_sub
    )
    f_prt, _ = _append_terminal_obs_and_s2(
        s1_pref, h_tokens, s_cur, sp["s1_tpls"][:sub_n, budget], sp["s1_m1"][:sub_n, budget], sp["s1_m2"][:sub_n, budget], s2_pert
    )

    cut = budget + 1 + t_probe
    peek_max = 0.0
    for arm in ARMS_1_16:
        o_ref = run_o1_cabinet_1_16(models[arm], f_ref, rm_ref, qout_by_arm[arm], cfg_by_arm[arm], arm, gates, return_mode_entropy=False, check_spd_steps=False)["logits"][:, :cut]
        o_prt = run_o1_cabinet_1_16(models[arm], f_prt, rm_ref, qout_by_arm[arm], cfg_by_arm[arm], arm, gates, return_mode_entropy=False, check_spd_steps=False)["logits"][:, :cut]
        peek_max = max(peek_max, float(np.max(np.abs(o_ref - o_prt))))
    return float(peek_max)


def _eval_stage_1_16_3_s5(
    seed: int,
    models: dict[str, torch.nn.Module],
    dn_model: torch.nn.Module,
    tf_model: torch.nn.Module,
    qout_by_arm: dict[str, dict[str, Any]],
    cfg_by_arm: dict[str, dict[str, Any]],
    gates: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    s5 = build_s5_splits(seed, n_val=48, n_test=96)
    maj_lp, cond_p_prior = _fit_train_marginals(s5["train"])
    t_grid = list(gates.get("t_grid", [0.6, 0.8, 1.0, 1.25, 1.5, 2.0]))

    val_in = prepare_stress_inputs(s5["val"]["session2_split"], device)
    test_in = prepare_stress_inputs(s5["test"]["session2_split"], device)
    val_ref = val_in["stream_tokens"].clone()
    test_ref = test_in["stream_tokens"].clone()

    all_torch_equal = True
    raw_seq_logits: dict[str, dict[str, dict[int, np.ndarray]]] = {
        "val": {"CausalTF-RoPE-Fair": {}, "GatedDeltaNet-Fair": {}},
        "test": {"CausalTF-RoPE-Fair": {}, "GatedDeltaNet-Fair": {}},
    }
    out_splits: dict[str, dict[str, dict[str, Any]]] = {
        "val": {str(b): {} for b in S5_BUDGETS},
        "test": {str(b): {} for b in S5_BUDGETS},
    }
    mode_entropy_vs_probes: dict[str, dict[str, dict[str, float]]] = {"val": {}, "test": {}}
    spd_stats_s5: dict[str, Any] = {}
    ref_test_b3_logits: dict[str, np.ndarray] = {}

    for split_name, sp, s2_in, s2_ref in (("val", s5["val"], val_in, val_ref), ("test", s5["test"], test_in, test_ref)):
        # 0p-Majority + 0p-ActionMarginal + Seq Rivals
        for b in S5_BUDGETS:
            bs = str(b)
            lg_maj, obs_maj = _run_zero_param_arm(
                "0p-Majority", maj_lp, cond_p_prior,
                sp["s1_init_states"], sp["s1_tpls"], sp["s1_m1"], sp["s1_m2"],
                sp["sim"], s2_ref.clone(), b, seed,
            )
            eq_maj = bool(torch.equal(obs_maj, s2_ref))
            all_torch_equal = all_torch_equal and eq_maj
            assert eq_maj
            out_splits[split_name][bs]["0p-Majority"] = _report_s5_split_metrics(sp, lg_maj, s2_in["targets"], s2_in["eval_mask"])

            lg_am, obs_am = _run_zero_param_arm(
                "0p-ActionMarginal", maj_lp, cond_p_prior,
                sp["s1_init_states"], sp["s1_tpls"], sp["s1_m1"], sp["s1_m2"],
                sp["sim"], s2_ref.clone(), b, seed,
            )
            eq_am = bool(torch.equal(obs_am, s2_ref))
            all_torch_equal = all_torch_equal and eq_am
            assert eq_am
            out_splits[split_name][bs]["0p-ActionMarginal"] = _report_s5_split_metrics(sp, lg_am, s2_in["targets"], s2_in["eval_mask"])

            lg_ctf, obs_ctf = _run_seq_entropy_arm(
                tf_model, sp["s1_init_states"], sp["s1_tpls"], sp["s1_m1"], sp["s1_m2"],
                sp["sim"], s2_ref.clone(), b,
            )
            eq_ctf = bool(torch.equal(obs_ctf, s2_ref))
            all_torch_equal = all_torch_equal and eq_ctf
            assert eq_ctf
            raw_seq_logits[split_name]["CausalTF-RoPE-Fair"][b] = lg_ctf

            lg_gdn, obs_gdn = _run_seq_entropy_arm(
                dn_model, sp["s1_init_states"], sp["s1_tpls"], sp["s1_m1"], sp["s1_m2"],
                sp["sim"], s2_ref.clone(), b,
            )
            eq_gdn = bool(torch.equal(obs_gdn, s2_ref))
            all_torch_equal = all_torch_equal and eq_gdn
            assert eq_gdn
            raw_seq_logits[split_name]["GatedDeltaNet-Fair"][b] = lg_gdn

        # Bayes-Oracle ceiling on identical s2_ref
        bayes_res = eval_bayes_s5_ceiling(sp, s2_ref.clone(), budgets=S5_BUDGETS)
        for b in S5_BUDGETS:
            out_splits[split_name][str(b)]["Bayes-Oracle"] = {"all": bayes_res[str(b)]}

        # G0..G6 PassiveRandom & ActiveEIG
        for arm in ARMS_1_16:
            p_key = f"{arm}-PassiveRandom"
            e_key = f"{arm}-ActiveEIG"

            for b in S5_BUDGETS:
                bs = str(b)
                o_p, obs_p = _rollout_s5_cabinet_passive(
                    models[arm], arm, qout_by_arm[arm], cfg_by_arm[arm], gates, sp, s2_ref.clone(), b, seed
                )
                eq_p = bool(torch.equal(obs_p, s2_ref))
                all_torch_equal = all_torch_equal and eq_p
                assert eq_p
                assert int(o_p["nan_inf_count"]) == 0 and float(o_p["min_eig_lambda"]) > 0.0
                out_splits[split_name][bs][p_key] = _report_s5_split_metrics(sp, o_p["logits_s2"], s2_in["targets"], s2_in["eval_mask"])

            eig_by_b, ent_by_b, obs_e = _rollout_s5_cabinet_active_eig(
                models[arm], arm, qout_by_arm[arm], cfg_by_arm[arm], gates, sp, s2_ref.clone(), S5_BUDGETS
            )
            eq_e = bool(torch.equal(obs_e, s2_ref))
            all_torch_equal = all_torch_equal and eq_e
            assert eq_e
            for b in S5_BUDGETS:
                bs = str(b)
                o_e = eig_by_b[b]
                assert int(o_e["nan_inf_count"]) == 0 and float(o_e["min_eig_lambda"]) > 0.0
                m_e = _report_s5_split_metrics(sp, o_e["logits_s2"], s2_in["targets"], s2_in["eval_mask"])
                out_splits[split_name][bs][arm] = m_e
                out_splits[split_name][bs][e_key] = m_e
                if split_name == "test" and b == 3:
                    ref_test_b3_logits[arm] = np.asarray(o_e["logits_s2"], dtype=np.float64)
                    spd_stats_s5[arm] = {
                        "cond_lambda_mean": float(o_e["cond_lambda_mean"]),
                        "cond_lambda_max": float(o_e["cond_lambda_max"]),
                        "min_eig_lambda": float(o_e["min_eig_lambda"]),
                        "nan_inf_count": int(o_e["nan_inf_count"]),
                        "unsolved_cabinet_attn_leak_frac": float(o_e.get("unsolved_cabinet_attn_leak_frac", 0.0)),
                    }
            if arm in MODE_ARMS_1_16:
                mode_entropy_vs_probes[split_name][arm] = {str(k): float(v) for k, v in sorted(ent_by_b.items())}

    # Symmetric Val T* calibration for TF and GDN rivals
    seq_t_vals: dict[str, float] = {}
    val_tg_all = np.concatenate([val_in["targets"][val_in["eval_mask"]] for _ in S5_BUDGETS], axis=0)
    for r_name, alias_name in (
        ("CausalTF-RoPE-Fair", "CausalTF-EntropyExplore"),
        ("GatedDeltaNet-Fair", "GatedDeltaNet-EntropyExplore"),
    ):
        vl = np.concatenate([raw_seq_logits["val"][r_name][b][val_in["eval_mask"]] for b in S5_BUDGETS], axis=0)
        t_star, _ = fit_temperature_on_val(vl, val_tg_all, t_grid)
        seq_t_vals[r_name] = float(t_star)
        for split_name, sp, s2_in in (("val", s5["val"], val_in), ("test", s5["test"], test_in)):
            for b in S5_BUDGETS:
                cal_lg = bayescal_dir_logits(
                    raw_seq_logits[split_name][r_name][b],
                    t_val=float(t_star),
                    kappa=0.0,
                    dir_var=np.zeros(raw_seq_logits[split_name][r_name][b].shape[:2]),
                )
                m_cal = _report_s5_split_metrics(sp, cal_lg, s2_in["targets"], s2_in["eval_mask"])
                out_splits[split_name][str(b)][r_name] = m_cal
                out_splits[split_name][str(b)][alias_name] = m_cal

    # Anti-cheat: future_peek_max & y_test_scramble_gap
    future_peek_max = _check_s5_causality_and_scramble(models, qout_by_arm, cfg_by_arm, gates, s5["test"], device)
    test_tg_orig = s5["test"]["session2_split"].targets.copy()
    rng_sc = np.random.default_rng(int(seed) + 9991)
    s5["test"]["session2_split"].targets = rng_sc.permutation(test_tg_orig.reshape(-1)).reshape(test_tg_orig.shape)
    scramble_max = 0.0
    for arm in ARMS_1_16:
        eig_sc, _, _ = _rollout_s5_cabinet_active_eig(
            models[arm], arm, qout_by_arm[arm], cfg_by_arm[arm], gates, s5["test"], test_ref.clone(), (3,)
        )
        scramble_max = max(scramble_max, float(np.max(np.abs(eig_sc[3]["logits_s2"] - ref_test_b3_logits[arm]))))
    s5["test"]["session2_split"].targets = test_tg_orig

    # Highlight S5@B=3 and S5@B=6 subslice breakdowns & sample efficiency gains on Test
    ctf_b3 = float(out_splits["test"]["3"]["CausalTF-RoPE-Fair"]["all"]["acc"])
    gdn_b3 = float(out_splits["test"]["3"]["GatedDeltaNet-Fair"]["all"]["acc"])
    summary_b3_b6: dict[str, Any] = {}
    for arm in ARMS_1_16:
        e_b3 = out_splits["test"]["3"][f"{arm}-ActiveEIG"]
        e_b6 = out_splits["test"]["6"][f"{arm}-ActiveEIG"]
        p_b3 = out_splits["test"]["3"][f"{arm}-PassiveRandom"]
        p_b6 = out_splits["test"]["6"][f"{arm}-PassiveRandom"]
        summary_b3_b6[arm] = {
            "active_eig_b3": e_b3,
            "active_eig_b6": e_b6,
            "passive_random_b3": p_b3,
            "passive_random_b6": p_b6,
            "eig_b3_minus_random_b3": float(e_b3["all"]["acc"] - p_b3["all"]["acc"]),
            "eig_b3_minus_random_b6": float(e_b3["all"]["acc"] - p_b6["all"]["acc"]),
            "eig_b3_minus_ctf_b3": float(e_b3["all"]["acc"] - ctf_b3),
            "eig_b3_minus_gdn_b3": float(e_b3["all"]["acc"] - gdn_b3),
        }

    # Bayes-Oracle dominance check across S5 test budgets
    bayes_dom_violations: list[str] = []
    bayes_dom_min_margin = float("inf")
    for b in S5_BUDGETS:
        bs = str(b)
        b_acc = float(out_splits["test"][bs]["Bayes-Oracle"]["all"]["acc"])
        other_accs = [
            (k, float(v["all"]["acc"]))
            for k, v in out_splits["test"][bs].items()
            if k != "Bayes-Oracle"
        ]
        max_k, max_acc = max(other_accs, key=lambda kv: kv[1])
        margin = b_acc - max_acc
        bayes_dom_min_margin = min(bayes_dom_min_margin, margin)
        if margin < -1e-3:
            bayes_dom_violations.append(f"S5@B={bs}: Bayes={b_acc:.4f} < {max_k}={max_acc:.4f}")

    return {
        "budgets": list(S5_BUDGETS),
        "seq_t_vals": seq_t_vals,
        "val": out_splits["val"],
        "test": out_splits["test"],
        "test_summary_b3_b6": summary_b3_b6,
        "mode_entropy_vs_probes": mode_entropy_vs_probes,
        "spd_stats_s5_b3": spd_stats_s5,
        "bayes_dominance": {
            "passed": len(bayes_dom_violations) == 0,
            "min_margin": float(bayes_dom_min_margin),
            "violations": bayes_dom_violations,
        },
        "session2_torch_equal_verified": bool(all_torch_equal),
        "future_peek_max": float(future_peek_max),
        "y_test_scramble_gap": float(scramble_max),
    }


def _eval_stage_1_16_4_long_horizon(
    seed: int,
    models: dict[str, torch.nn.Module],
    dn_model: torch.nn.Module,
    tf_model: torch.nn.Module,
    qout_by_arm: dict[str, dict[str, Any]],
    cfg_by_arm: dict[str, dict[str, Any]],
    maj_lp: np.ndarray,
    cond_lp: np.ndarray,
    gates: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed) * 1000003 + 11602)
    t_sweep = [int(t) for t in gates.get("t_sweep", [32, 128, 512, 2048])]
    h_sweep = [int(h) for h in gates.get("h_sweep", [4, 8, 16, 32])]
    n_2a = int(gates.get("n_2a", 24))
    n_2b = int(gates.get("n_2b", 48))

    # 2A: T = 32, 128, 512, 2048
    res_2a: dict[str, Any] = {}
    bytes_by_arm: dict[str, list[int]] = {arm: [] for arm in ARMS_1_16}
    for t_len in t_sweep:
        sp = _build_2a_split(t_len, n_2a, rng)
        inp = prepare_stress_inputs(sp, device)
        tok_ref = inp["stream_tokens"].clone()
        rm_ref = inp["reset_mask"].clone()

        lg_maj, lg_am = _zero_param_preds(tok_ref.cpu().numpy(), maj_lp, cond_lp)
        lg_ctf = _chunked_seq_forward(tf_model, tok_ref, rm_ref, chunk_b=8)
        lg_gdn = _chunked_seq_forward(dn_model, tok_ref, rm_ref, chunk_b=8)
        lg_bay = causal_bayes_s1(tok_ref, rm_ref, k_drawers=8)

        fq_m = np.zeros_like(sp.eval_mask)
        fq_m[:, (3 * t_len) // 4 :] = True

        arms_metrics: dict[str, Any] = {}
        for an, lg in (
            ("0p-Majority", lg_maj),
            ("0p-ActionMarginal", lg_am),
            ("CausalTF-RoPE-Fair", lg_ctf),
            ("GatedDeltaNet-Fair", lg_gdn),
            ("Bayes-Oracle", lg_bay),
        ):
            arms_metrics[an] = {
                "all_acc": nll_acc_from_logits(lg, sp.targets, mask=sp.eval_mask)["acc"],
                "final_quarter_acc": nll_acc_from_logits(lg, sp.targets, mask=fq_m)["acc"],
            }

        arm_diags: dict[str, Any] = {}
        for arm in ARMS_1_16:
            assert torch.equal(inp["stream_tokens"], tok_ref)
            o_arm = run_o1_cabinet_1_16(
                models[arm], tok_ref, rm_ref, qout_by_arm[arm], cfg_by_arm[arm], arm, gates,
                return_mode_entropy=(arm in MODE_ARMS_1_16),
                check_spd_steps=True,
            )
            assert int(o_arm["nan_inf_count"]) == 0 and float(o_arm["min_eig_lambda"]) > 0.0
            lg_a = np.asarray(o_arm["logits"], dtype=np.float64)
            arms_metrics[arm] = {
                "all_acc": nll_acc_from_logits(lg_a, sp.targets, mask=sp.eval_mask)["acc"],
                "final_quarter_acc": nll_acc_from_logits(lg_a, sp.targets, mask=fq_m)["acc"],
            }
            sb = int(o_arm["o1_state_bytes"])
            bytes_by_arm[arm].append(sb)
            arm_diags[arm] = {
                "o1_state_bytes": sb,
                "cond_lambda_mean": float(o_arm["cond_lambda_mean"]),
                "cond_lambda_max": float(o_arm["cond_lambda_max"]),
                "min_eig_lambda": float(o_arm["min_eig_lambda"]),
                "nan_inf_count": int(o_arm["nan_inf_count"]),
                "ms_per_step": float(o_arm["ms_per_step"]),
                "unsolved_cabinet_attn_leak_frac": float(o_arm.get("unsolved_cabinet_attn_leak_frac", 0.0)),
            }

        res_2a[str(t_len)] = {"arms": arms_metrics, "diagnostics": arm_diags}

    # 2B: H = 4, 8, 16, 32
    res_2b: dict[str, Any] = {}
    for h_hops in h_sweep:
        sp = _build_2b_split(h_hops, n_2b, rng)
        inp = prepare_stress_inputs(sp, device)
        tok_ref = inp["stream_tokens"].clone()
        rm_ref = inp["reset_mask"].clone()

        lg_maj, lg_am = _zero_param_preds(tok_ref.cpu().numpy(), maj_lp, cond_lp)
        lg_ctf = _chunked_seq_forward(tf_model, tok_ref, rm_ref, chunk_b=16)
        lg_gdn = _chunked_seq_forward(dn_model, tok_ref, rm_ref, chunk_b=16)
        lg_bay = causal_bayes_s3(tok_ref, rm_ref)

        arms_metrics_2b: dict[str, Any] = {}
        for an, lg in (
            ("0p-Majority", lg_maj),
            ("0p-ActionMarginal", lg_am),
            ("CausalTF-RoPE-Fair", lg_ctf),
            ("GatedDeltaNet-Fair", lg_gdn),
            ("Bayes-Oracle", lg_bay),
        ):
            arms_metrics_2b[an] = {
                "all_acc": nll_acc_from_logits(lg, sp.targets, mask=sp.eval_mask)["acc"],
                "core_acc": nll_acc_from_logits(lg, sp.targets, mask=sp.meta["core_mask"])["acc"],
                "ctx_acc": nll_acc_from_logits(lg, sp.targets, mask=sp.meta["ctx_mask"])["acc"],
            }

        arm_diags_2b: dict[str, Any] = {}
        for arm in ARMS_1_16:
            o_arm = run_o1_cabinet_1_16(
                models[arm], tok_ref, rm_ref, qout_by_arm[arm], cfg_by_arm[arm], arm, gates,
                return_mode_entropy=(arm in MODE_ARMS_1_16),
                check_spd_steps=True,
            )
            assert int(o_arm["nan_inf_count"]) == 0 and float(o_arm["min_eig_lambda"]) > 0.0
            lg_a = np.asarray(o_arm["logits"], dtype=np.float64)
            arms_metrics_2b[arm] = {
                "all_acc": nll_acc_from_logits(lg_a, sp.targets, mask=sp.eval_mask)["acc"],
                "core_acc": nll_acc_from_logits(lg_a, sp.targets, mask=sp.meta["core_mask"])["acc"],
                "ctx_acc": nll_acc_from_logits(lg_a, sp.targets, mask=sp.meta["ctx_mask"])["acc"],
            }
            sb = int(o_arm["o1_state_bytes"])
            bytes_by_arm[arm].append(sb)
            arm_diags_2b[arm] = {
                "o1_state_bytes": sb,
                "cond_lambda_mean": float(o_arm["cond_lambda_mean"]),
                "cond_lambda_max": float(o_arm["cond_lambda_max"]),
                "min_eig_lambda": float(o_arm["min_eig_lambda"]),
                "nan_inf_count": int(o_arm["nan_inf_count"]),
                "ms_per_step": float(o_arm["ms_per_step"]),
                "unsolved_cabinet_attn_leak_frac": float(o_arm.get("unsolved_cabinet_attn_leak_frac", 0.0)),
            }

        res_2b[str(h_hops)] = {"arms": arms_metrics_2b, "diagnostics": arm_diags_2b}

    # Slopes, O(1) byte invariance (T32..T2048 & H4..H32), and learned q_riccati
    all_arms_2a = list(ARMS_1_16) + ["0p-Majority", "0p-ActionMarginal", "CausalTF-RoPE-Fair", "GatedDeltaNet-Fair", "Bayes-Oracle"]
    slope_2048_512: dict[str, float] = {}
    if "2048" in res_2a and "512" in res_2a:
        for an in all_arms_2a:
            fq_2048 = float(res_2a["2048"]["arms"][an]["final_quarter_acc"])
            fq_512 = float(res_2a["512"]["arms"][an]["final_quarter_acc"])
            slope_2048_512[an] = float(fq_2048 - fq_512)

    o1_byte_audit: dict[str, Any] = {}
    for arm in ARMS_1_16:
        bvals = bytes_by_arm[arm]
        bdiff = int(max(bvals) - min(bvals)) if bvals else 0
        assert bdiff == 0, f"O(1) state byte mismatch for {arm}: {bvals}"
        o1_byte_audit[arm] = {
            "o1_state_bytes_by_t": {
                str(t_len): int(res_2a[str(t_len)]["diagnostics"][arm]["o1_state_bytes"])
                for t_len in t_sweep
            },
            "o1_state_bytes_t32": int(res_2a[str(t_sweep[0])]["diagnostics"][arm]["o1_state_bytes"]),
            "o1_state_bytes_t2048": int(res_2a[str(t_sweep[-1])]["diagnostics"][arm]["o1_state_bytes"]),
            "byte_diff": bdiff,
        }

    # Bayes-Oracle dominance check across 2A and 2B
    dom_violations: list[str] = []
    dom_min_margin = float("inf")
    for t_len in t_sweep:
        ts = str(t_len)
        for metric_k in ("all_acc", "final_quarter_acc"):
            b_v = float(res_2a[ts]["arms"]["Bayes-Oracle"][metric_k])
            max_k, max_v = max(
                ((k, float(v[metric_k])) for k, v in res_2a[ts]["arms"].items() if k != "Bayes-Oracle"),
                key=lambda kv: kv[1],
            )
            margin = b_v - max_v
            dom_min_margin = min(dom_min_margin, margin)
            if margin < -1e-3:
                dom_violations.append(f"2A_T{ts}.{metric_k}: Bayes={b_v:.4f} < {max_k}={max_v:.4f}")
    for h_hops in h_sweep:
        hs = str(h_hops)
        for metric_k in ("all_acc", "core_acc", "ctx_acc"):
            b_v = float(res_2b[hs]["arms"]["Bayes-Oracle"][metric_k])
            max_k, max_v = max(
                ((k, float(v[metric_k])) for k, v in res_2b[hs]["arms"].items() if k != "Bayes-Oracle"),
                key=lambda kv: kv[1],
            )
            margin = b_v - max_v
            dom_min_margin = min(dom_min_margin, margin)
            if margin < -1e-3:
                dom_violations.append(f"2B_H{hs}.{metric_k}: Bayes={b_v:.4f} < {max_k}={max_v:.4f}")

    learned_q_riccati: dict[str, Any] = {}
    for arm in RICCATI_ARMS_1_16:
        mod = models[arm]
        if hasattr(mod, "theta_q"):
            q_val = F.softplus(getattr(mod, "theta_q").detach().to(dtype=torch.float32)).cpu().numpy()
            learned_q_riccati[arm] = {
                "mean": float(np.mean(q_val)),
                "min": float(np.min(q_val)),
                "max": float(np.max(q_val)),
                "values": [float(x) for x in q_val.reshape(-1).tolist()],
            }

    return {
        "t_sweep": t_sweep,
        "h_sweep": h_sweep,
        "audit_2A_stream_length": res_2a,
        "audit_2B_transitive_hops": res_2b,
        "T2048_minus_T512_final_qtr_slope": slope_2048_512,
        "o1_byte_audit": o1_byte_audit,
        "bayes_dominance": {
            "passed": len(dom_violations) == 0,
            "min_margin": float(dom_min_margin),
            "violations": dom_violations,
        },
        "learned_q_riccati": learned_q_riccati,
    }


def _load_gates_local() -> dict[str, Any]:
    return json.loads((Path(__file__).resolve().parent / "gates.json").read_text())


def run_ext_seed_1_16(
    seed: int,
    repeat: bool = False,
    gates: dict[str, Any] | None = None,
    device_str: str = "cuda:0",
) -> dict[str, Any]:
    """Run Stage 1.16:3 (S5 active EIG) + 1.16:4 (2A T=32..2048 & 2B H=4..32 zero-retrain) from cached models."""
    t0 = time.perf_counter()
    if gates is None:
        gates = _load_gates_local()
    dev = _resolve_device(device_str)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    seed_all(seed)

    models, dn_model, tf_model = _load_cached_models(int(seed), bool(repeat), gates, dev)
    suite = build_stress_suite(seed)
    val_s1_in = prepare_stress_inputs(suite["S1"]["val"], dev)
    maj_lp, cond_lp = _train_zero_param_lps(suite, dev)

    qout_by_arm = {arm: _call_calibrate_qout(models[arm], arm, val_s1_in, gates) for arm in ARMS_1_16}
    cfg_by_arm = {arm: _cabinet_cfg_for_arm(arm, gates) for arm in ARMS_1_16}

    stage_1_16_3 = _eval_stage_1_16_3_s5(int(seed), models, dn_model, tf_model, qout_by_arm, cfg_by_arm, gates, dev)
    stage_1_16_4 = _eval_stage_1_16_4_long_horizon(int(seed), models, dn_model, tf_model, qout_by_arm, cfg_by_arm, maj_lp, cond_lp, gates, dev)
    peak_vram_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0)) if dev.type == "cuda" else 0.0

    return {
        "stage": str(gates.get("stage", "v1_16_core")),
        "phase": "ext",
        "seed": int(seed),
        "repeat": bool(repeat),
        "compute": device_report(),
        "public_beat_claim": False,
        "is_general_model": False,
        "stage_1_16_3_s5": stage_1_16_3,
        "stage_1_16_4_long_horizon": stage_1_16_4,
        "peak_vram_mib": peak_vram_mib,
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def run_seed_1_16_ext(
    seed: int,
    repeat: bool = False,
    device: str = "cuda:0",
    gates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Exported Stage 1.16 extended audit entrypoint (wraps run_ext_seed_1_16)."""
    if gates is None:
        gates = _load_gates_local()
    return run_ext_seed_1_16(seed=seed, repeat=repeat, gates=gates, device_str=device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1.16:3 & 1.16:4 Extended Audit (S5 & 2A/2B)")
    parser.add_argument("--phase", type=str, default="ext")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=209)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:1")
    args = parser.parse_args()
    del args.phase

    gates = _load_gates_local()
    res = run_ext_seed_1_16(seed=int(args.seed), repeat=bool(args.repeat), gates=gates, device_str=str(args.device))

    out_dir = Path(__file__).resolve().parents[2] / "public" / "data" / "v1_16_core"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        fname = f"seed_{int(args.seed)}_ext_smoke.json"
    elif args.repeat:
        fname = f"seed_{int(args.seed)}_ext_repeat.json"
    else:
        fname = f"seed_{int(args.seed)}_ext.json"
    out_path = out_dir / fname
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({
        "saved": str(out_path),
        "wall_clock_s": res["wall_clock_s"],
        "session2_torch_equal_verified": res["stage_1_16_3_s5"]["session2_torch_equal_verified"],
        "future_peek_max": res["stage_1_16_3_s5"]["future_peek_max"],
        "y_test_scramble_gap": res["stage_1_16_3_s5"]["y_test_scramble_gap"],
    }, indent=2))


if __name__ == "__main__":
    main()
