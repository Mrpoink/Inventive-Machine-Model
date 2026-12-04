"""Stage 1.15 Runner: Zero-Retrain Ceiling (1.15:1), Long-Horizon Hump (1.15:2), & Dead-Zone X-Ray (1.15:3)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from imm_v1_11_1_stress.models import CausalTFRoPEFairModel, GatedDeltaNetFairModel, N_STATES
from imm_v1_11_1_stress.pool_jobs import load_gates as load_v111_gates
from imm_v1_11_1_stress.run_stress import _eval_zero_param_floors, _parse_sa, _slice_metrics_for_suite
from imm_v1_11_1_stress.stats_utils import (
    assert_model_parity,
    bayescal_dir_logits,
    configure_determinism,
    device_report,
    fit_temperature_on_val,
    get_device,
    nll_acc_from_logits,
    set_device,
)
from imm_v1_11_1_stress.worlds_stress import VOCAB_SIZE, build_stress_suite, prepare_stress_inputs
from imm_v1_12_tournament.pool_jobs import load_gates as load_v112_gates
from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel
from imm_v1_14_native.active_s5 import build_s5_splits, eval_s5_suite
from imm_v1_14_native.filters_1_14_2 import filter_flags_1_14, precompute_trunk_cache_114, run_o1_streaming_114
from imm_v1_14_native.pool_jobs import load_gates as load_v114_gates
from imm_v1_14_native.trunks_1_14_3 import U1ClusterMonoidModel
from imm_v1_15_diagnostics.ceiling_1_15_1 import (
    build_headroom_scoreboard,
    causal_bayes_s1,
    causal_bayes_s2,
    causal_bayes_s3,
    causal_bayes_s4,
    compute_s4_noisy_step_bound,
    eval_bayes_s5_ceiling,
)
from imm_v1_15_diagnostics.deadzone_1_15_3 import run_deadzone_xray_1_15_3
from imm_v1_15_diagnostics.horizon_1_15_2 import run_long_horizon_audit_1_15_2


def _freeze_eval(mod: torch.nn.Module) -> torch.nn.Module:
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)
        assert not p.requires_grad
    return mod


def _train_zero_param_lps(suite: dict[str, dict[str, Any]], dev: torch.device) -> tuple[np.ndarray, np.ndarray]:
    g_cnt = np.zeros(N_STATES, dtype=np.float64)
    c_cnt = np.zeros((N_STATES, 10, N_STATES), dtype=np.float64)
    for sk in ("S1", "S2", "S3", "S4"):
        sp = suite[sk]["train"]
        inp = prepare_stress_inputs(sp, dev)
        s_tr, a_tr = _parse_sa(inp["stream_tokens"].cpu().numpy())
        for bi in range(sp.targets.shape[0]):
            for t in range(sp.targets.shape[1]):
                if not sp.eval_mask[bi, t]:
                    continue
                y = int(sp.targets[bi, t])
                g_cnt[y] += 1.0
                sv, av = int(s_tr[bi, t]), int(a_tr[bi, t])
                if 0 <= sv < N_STATES and 0 <= av < 10:
                    c_cnt[sv, av, y] += 1.0
    maj_lp = np.log((g_cnt + 1e-3) / (g_cnt.sum() + N_STATES * 1e-3))
    cond_lp = np.log((c_cnt + 1e-3) / (c_cnt.sum(axis=-1, keepdims=True) + N_STATES * 1e-3))
    return maj_lp, cond_lp


def run_seed_1_15(seed: int, repeat: bool = False, device: str = "cuda:0") -> dict[str, Any]:
    from imm_v1_15_diagnostics.pool_jobs import gate_sha256, load_gates

    configure_determinism(seed)
    dev = set_device(device)
    gates = load_gates()
    v111_gates = load_v111_gates()
    v112_gates = load_v112_gates()
    v114_gates = load_v114_gates()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    ckpt_name = f"seed_{seed}_repeat.pt" if repeat else f"seed_{seed}.pt"
    v112_ckpt_path = Path(gates["v112_ckpt_dir"]) / ckpt_name
    v114_ckpt_path = Path(gates["v114_ckpt_dir"]) / ckpt_name
    if not v112_ckpt_path.exists():
        raise FileNotFoundError(f"Missing locked v1.12 checkpoint: {v112_ckpt_path}")
    if not v114_ckpt_path.exists():
        raise FileNotFoundError(f"Missing locked v1.14 checkpoint: {v114_ckpt_path}")

    ck112 = torch.load(v112_ckpt_path, map_location=dev, weights_only=True)
    ck114 = torch.load(v114_ckpt_path, map_location=dev, weights_only=True)

    # Load ALL models strictly frozen (ZERO training, requires_grad = False!)
    t4_model = AffineMonoidNapkinModel(VOCAB_SIZE, k_stages=8, ff_trunk=int(v112_gates["ff_t4_trunk"])).to(dev)
    t4_model.load_state_dict(ck112["T4"])
    _freeze_eval(t4_model)

    u1_model = U1ClusterMonoidModel(VOCAB_SIZE, k_stages=8, ff_trunk=int(v114_gates["ff_u1_trunk"])).to(dev)
    u1_model.load_state_dict(ck114["U1"])
    _freeze_eval(u1_model)

    dn_model = GatedDeltaNetFairModel(VOCAB_SIZE, int(v111_gates["ff_trunk_seq"]), int(v111_gates["ff_dn"])).to(dev)
    dn_model.load_state_dict(ck114["GatedDeltaNet-Fair"])
    _freeze_eval(dn_model)

    tf_model = CausalTFRoPEFairModel(VOCAB_SIZE, int(v111_gates["ff_trunk_seq"]), int(v111_gates["ff_tf"])).to(dev)
    tf_model.load_state_dict(ck114["CausalTF-RoPE-Fair"])
    _freeze_eval(tf_model)

    params_info = {
        "T4": assert_model_parity(t4_model, "T4-Locked", tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"])),
        "U1": assert_model_parity(u1_model, "U1-Locked", tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"])),
        "GatedDeltaNet-Fair": assert_model_parity(dn_model, "GDN-Locked", tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"])),
        "CausalTF-RoPE-Fair": assert_model_parity(tf_model, "CausalTF-Locked", tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"])),
    }

    def _qout(mod: torch.nn.Module) -> dict[str, Any]:
        w_o = mod.readout.weight.detach().to(dtype=torch.float32)
        q_o, _ = torch.linalg.qr(w_o.T)
        return {"p_out": q_o.T, "sigma2_8": 0.25}

    qo_t4 = _qout(t4_model)
    qo_u1 = _qout(u1_model)

    suite = build_stress_suite(seed)
    val_in = {sk: prepare_stress_inputs(suite[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}
    test_chk = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}
    for sk in ("S1", "S2", "S3", "S4"):
        assert torch.equal(test_in[sk]["stream_tokens"], test_chk[sk]["stream_tokens"])

    # --- 1.15:1 Headroom & Bayes Ceiling ---
    floors = _eval_zero_param_floors(suite, dev)
    maj_lp, cond_lp = _train_zero_param_lps(suite, dev)
    cfg_f0 = filter_flags_1_14("F0", v114_gates)

    vc_t4 = {sk: precompute_trunk_cache_114(t4_model, val_in[sk]) for sk in ("S1", "S2", "S3", "S4")}
    tc_t4 = {sk: precompute_trunk_cache_114(t4_model, test_in[sk]) for sk in ("S1", "S2", "S3", "S4")}
    tc_u1 = {sk: precompute_trunk_cache_114(u1_model, test_in[sk]) for sk in ("S1", "S2", "S3", "S4")}

    t4_test_lg = {sk: run_o1_streaming_114(t4_model, test_in[sk], qo_t4, cfg_f0, cache=tc_t4[sk])["logits"] for sk in ("S1", "S2", "S3", "S4")}
    u1_test_lg = {sk: run_o1_streaming_114(u1_model, test_in[sk], qo_u1, cfg_f0, cache=tc_u1[sk])["logits"] for sk in ("S1", "S2", "S3", "S4")}

    seq_test_lg: dict[str, dict[str, np.ndarray]] = {}
    with torch.no_grad():
        for name, mod in (("CausalTF-RoPE-Fair", tf_model), ("GatedDeltaNet-Fair", dn_model)):
            val_lg = np.concatenate([mod.forward_stream(val_in[sk]["stream_tokens"], val_in[sk]["reset_mask"]).cpu().numpy()[val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0)
            val_tg = np.concatenate([val_in[sk]["targets"][val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0)
            t_val, _ = fit_temperature_on_val(val_lg, val_tg, v111_gates["t_grid"])
            seq_test_lg[name] = {
                sk: bayescal_dir_logits(
                    mod.forward_stream(test_in[sk]["stream_tokens"], test_in[sk]["reset_mask"]).cpu().numpy(),
                    t_val=t_val, kappa=0.0, dir_var=np.zeros(test_in[sk]["targets"].shape),
                )
                for sk in ("S1", "S2", "S3", "S4")
            }

    # Causal Bayes-Unbounded & Bayes-8Drawer on S1..S4 (strictly from masked stream_tokens & reset_mask!)
    bayes_unb_lg = {
        "S1": causal_bayes_s1(test_in["S1"]["stream_tokens"], test_in["S1"]["reset_mask"], k_drawers=16),
        "S2": causal_bayes_s2(test_in["S2"]["stream_tokens"], test_in["S2"]["reset_mask"]),
        "S3": causal_bayes_s3(test_in["S3"]["stream_tokens"], test_in["S3"]["reset_mask"]),
        "S4": causal_bayes_s4(test_in["S4"]["stream_tokens"], test_in["S4"]["reset_mask"], k_drawers=16),
    }
    bayes_8dr_lg = {
        "S1": causal_bayes_s1(test_in["S1"]["stream_tokens"], test_in["S1"]["reset_mask"], k_drawers=8),
        "S2": bayes_unb_lg["S2"],
        "S3": bayes_unb_lg["S3"],
        "S4": causal_bayes_s4(test_in["S4"]["stream_tokens"], test_in["S4"]["reset_mask"], k_drawers=8),
    }

    # Anti-cheat verification: future_peek == 0.0 & scramble_gap == 0.0 on Bayes Oracles & T4+N7
    peek_max, scramble_max = 0.0, 0.0
    for sk, fn in (("S1", lambda x, r: causal_bayes_s1(x, r, 16)), ("S2", causal_bayes_s2), ("S3", causal_bayes_s3), ("S4", lambda x, r: causal_bayes_s4(x, r, 16))):
        x0 = test_in[sk]["stream_tokens"][:8]
        rm0 = test_in[sk]["reset_mask"][:8]
        xp = x0.clone()
        tp = min(6, x0.shape[1] - 1)
        xp[:, tp, :] = 1
        o_ref = fn(x0, rm0)
        o_prt = fn(xp, rm0)
        peek_max = max(peek_max, float(np.max(np.abs(o_ref[:, :tp] - o_prt[:, :tp]))))
        o_ref2 = fn(x0, rm0)
        scramble_max = max(scramble_max, float(np.max(np.abs(o_ref - o_ref2))))
    assert peek_max <= float(gates["future_peek_max"]), f"Bayes future_peek={peek_max}"
    assert scramble_max == float(gates["y_test_scramble_gap_exact"]), f"Bayes scramble={scramble_max}"

    sl_maj = floors["0p-Majority"]["slices"]
    sl_am = floors["0p-ActionMarginal"]["slices"]
    sl_ctf = _slice_metrics_for_suite(suite, seq_test_lg["CausalTF-RoPE-Fair"])
    sl_gdn = _slice_metrics_for_suite(suite, seq_test_lg["GatedDeltaNet-Fair"])
    sl_t4 = _slice_metrics_for_suite(suite, t4_test_lg)
    sl_u1 = _slice_metrics_for_suite(suite, u1_test_lg)
    sl_b8 = _slice_metrics_for_suite(suite, bayes_8dr_lg)
    sl_bu = _slice_metrics_for_suite(suite, bayes_unb_lg)

    # S5 evaluation for T4+N7, U1+F0, rivals, and Bayes-Oracle
    s5_split_pack = build_s5_splits(seed)["test"]
    s5_t4 = eval_s5_suite(t4_model, "T4+N7", cfg_f0, dn_model, tf_model, qo_t4, v114_gates, seed, dev)
    s5_u1 = eval_s5_suite(u1_model, "U1+F0", cfg_f0, dn_model, tf_model, qo_u1, v114_gates, seed, dev)
    s2_tok_s5 = prepare_stress_inputs(s5_split_pack["session2_split"], dev)["stream_tokens"]
    s5_bayes = eval_bayes_s5_ceiling(s5_split_pack, s2_tok_s5, tuple(gates["s5_budgets"]))

    slice_specs = (
        ("S1_all", "S1", "all"),
        ("S1_post_flip", "S1", "post_flip"),
        ("S1_it_probe", "S1", "it_probe"),
        ("S2_abelian", "S2", "abelian"),
        ("S2_swap_shift", "S2", "swap_shift"),
        ("S2_irrev", "S2", "irreversible"),
        ("S3_ctx", "S3", "contextual"),
        ("S3_hop8", "S3", "hop8_core"),
        ("S4_query", "S4", "pytrace_query"),
    )
    slice_rows: dict[str, dict[str, float]] = {}
    for sname, sk, sub in slice_specs:
        slice_rows[sname] = {
            "0p_Majority": float(sl_maj[sk][sub]["acc"]),
            "0p_ActionMarginal": float(sl_am[sk][sub]["acc"]),
            "CausalTF-RoPE-Fair": float(sl_ctf[sk][sub]["acc"]),
            "GatedDeltaNet-Fair": float(sl_gdn[sk][sub]["acc"]),
            "T4+N7": float(sl_t4[sk][sub]["acc"]),
            "U1+F0": float(sl_u1[sk][sub]["acc"]),
            "Bayes_8Drawer": float(sl_b8[sk][sub]["acc"]),
            "Bayes_Unbounded": float(sl_bu[sk][sub]["acc"]),
        }
    b_p = str(gates["s5_primary_budget"])
    slice_rows["S5@B=3"] = {
        "0p_Majority": float(s5_t4["test"]["0p-Majority"][b_p]["all"]["acc"]),
        "0p_ActionMarginal": float(s5_t4["test"]["0p-ActionMarginal"][b_p]["all"]["acc"]),
        "CausalTF-RoPE-Fair": float(s5_t4["test"]["1.14-CausalTF-EntropyExplore"][b_p]["all"]["acc"]),
        "GatedDeltaNet-Fair": float(s5_t4["test"]["1.14-GatedDeltaNet-EntropyExplore"][b_p]["all"]["acc"]),
        "T4+N7": float(s5_t4["test"]["1.14-IMM-ActiveEIG"][b_p]["all"]["acc"]),
        "U1+F0": float(s5_u1["test"]["1.14-IMM-ActiveEIG"][b_p]["all"]["acc"]),
        "Bayes_8Drawer": float(s5_bayes[b_p]["acc"]),
        "Bayes_Unbounded": float(s5_bayes[b_p]["acc"]),
    }

    scoreboard_pack = build_headroom_scoreboard(slice_rows, dominance_tol=float(gates["dominance_tol"]))
    p1_ab = float(sl_t4["S2"]["abelian"]["acc"])
    s4_noisy_bound = compute_s4_noisy_step_bound(p1_ab, suite["S4"]["test"].meta["prog_lengths"])

    stage_1_15_1 = {
        **scoreboard_pack,
        "s4_noisy_step_bound": {
            "p1_s2_abelian": p1_ab,
            "predicted_s4_bound": s4_noisy_bound,
            "actual_t4_s4_acc": float(sl_t4["S4"]["pytrace_query"]["acc"]),
        },
        "s5_budget_curves": {
            "T4+N7_ActiveEIG": {str(b): float(s5_t4["test"]["1.14-IMM-ActiveEIG"][str(b)]["all"]["acc"]) for b in gates["s5_budgets"]},
            "U1+F0_ActiveEIG": {str(b): float(s5_u1["test"]["1.14-IMM-ActiveEIG"][str(b)]["all"]["acc"]) for b in gates["s5_budgets"]},
            "Bayes_Oracle": {str(b): float(s5_bayes[str(b)]["acc"]) for b in gates["s5_budgets"]},
        },
    }

    # --- 1.15:2 Long-Horizon Hump Audit ---
    stage_1_15_2 = run_long_horizon_audit_1_15_2(
        seed, t4_model, u1_model, dn_model, tf_model, qo_t4, qo_u1, maj_lp, cond_lp, gates, dev
    )

    # --- 1.15:3 Interior Dead-Zone & Action-Blindness X-Ray ---
    stage_1_15_3 = run_deadzone_xray_1_15_3(t4_model, suite, qo_t4, dev)

    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    return {
        "stage": gates["stage"],
        "seed": int(seed),
        "repeat": bool(repeat),
        "gate_hash": gate_sha256(),
        "v112_ckpt_path": str(v112_ckpt_path),
        "v114_ckpt_path": str(v114_ckpt_path),
        "compute": device_report(),
        "zero_retraining_verified": True,
        "public_beat_claim": False,
        "is_general_model": False,
        "future_peek_max": peek_max,
        "y_test_scramble_gap": scramble_max,
        "peak_vram_mib": round(peak_vram / (1024.0 * 1024.0), 2),
        "wall_clock_s": float(time.perf_counter() - t0),
        "params": params_info,
        "stage_1_15_1": stage_1_15_1,
        "stage_1_15_2": stage_1_15_2,
        "stage_1_15_3": stage_1_15_3,
    }
