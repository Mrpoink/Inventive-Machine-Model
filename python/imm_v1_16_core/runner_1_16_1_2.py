"""Stage 1.16 Core Runner: 1.16:1 Endomorphic-Riccati-Modes Arms (G0..G6) & 1.16:2 Silent PyTrace X-Ray."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.managers import extract_stress_xray
from imm_v1_11_1_stress.models import D_STATE, N_STATES
from imm_v1_11_1_stress.run_stress import _eval_zero_param_floors, _slice_metrics_for_suite
from imm_v1_11_1_stress.stats_utils import (
    configure_determinism,
    device_report,
    get_device,
    nll_acc_from_logits,
    set_device,
)
from imm_v1_11_1_stress.worlds_stress import build_stress_suite, prepare_stress_inputs
from imm_v1_12_tournament.managers_1_12 import config_flags, precompute_trunk_cache, run_o1_streaming_manager
from imm_v1_12_tournament.tournament import _composite_score, _val_slices_from_outs
from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel
from imm_v1_14_native.runner_1_14 import _compute_post_flip_recovery_steps
from imm_v1_15_diagnostics.ceiling_1_15_1 import causal_bayes_s1, causal_bayes_s2, causal_bayes_s3, causal_bayes_s4
from imm_v1_15_diagnostics.deadzone_1_15_3 import _effective_rank
from imm_v1_15_diagnostics.horizon_1_15_2 import _build_2c_split, _zero_param_preds
from imm_v1_15_diagnostics.runner_1_15 import _train_zero_param_lps
from imm_v1_16_core.cabinets_1_16 import (
    eval_split_arm,
    load_or_build_v116_models,
    run_o1_cabinet_1_16,
)
from imm_v1_16_core.models_1_16 import (
    ARMS_1_16,
    _differentiable_riccati_rollout_loss,
    get_readout_basis,
    model_readout_logits,
)


def _verify_o1_bytes_all_lengths(
    model: Any,
    qo: dict[str, Any],
    arm_name: str,
    gates: dict[str, Any],
    dev: torch.device,
    seed: int | None = None,
) -> dict[str, Any]:
    """Verify O(1) state bytes are invariant across T lengths (full sweep on smoke_seed, 1..48 on pool seeds)."""
    lengths = (1, 12, 48, 512, 2048) if (seed is None or int(seed) == int(gates["smoke_seed"])) else (1, 12, 48)
    sizes: dict[str, int] = {}
    for t_len in lengths:
        x = torch.randint(10, 50, (1, t_len, 16), device=dev)
        rm = torch.zeros((1, t_len), dtype=torch.bool, device=dev)
        out = run_o1_cabinet_1_16(model, x, rm, qo, arm_name, gates, check_spd_steps=False)
        sizes[f"T{t_len}"] = int(out["o1_state_bytes"])
    diff = max(sizes.values()) - min(sizes.values())
    assert diff == int(gates.get("o1_byte_diff_exact", 0)), f"{arm_name} non-O(1) bytes: {sizes}"
    return {"sizes": sizes, "byte_diff": int(diff), "invariant": diff == 0}


def _verify_chicken_and_egg_synthetic(
    model: Any,
    gamma_prior: float,
    dev: torch.device,
) -> dict[str, Any]:
    """Verify unsolved bystander (Lambda == gamma_prior * I) gets exact 0.0 cross-attention weight."""
    if not getattr(model, "use_mid_xattn", False):
        return {"applicable": False, "unsolved_attn_max": 0.0, "v_diff_unsolved": 0.0}
    b, k_cab, k_st = 4, 8, int(model.k_stages)
    v_mid = torch.randn(b, D_STATE, device=dev)
    mu_b = torch.randn(b, k_cab, k_st, device=dev)
    if getattr(model, "use_meta_modes", False):
        lam_b = torch.full((b, k_cab, k_st), float(gamma_prior), device=dev)
    else:
        lam_b = torch.eye(k_st, device=dev).view(1, 1, k_st, k_st).expand(b, k_cab, k_st, k_st) * float(gamma_prior)
    occ = torch.ones(b, k_cab, device=dev, dtype=torch.bool)
    slf = torch.zeros(b, k_cab, device=dev, dtype=torch.bool)
    slf[:, 0] = True
    with torch.no_grad():
        v_out, attn_w, leak = model.apply_mid_cross_attention(v_mid, mu_b, lam_b, occ, slf, gamma_prior=gamma_prior)
    unsolved_attn_max = float(attn_w.abs().max().item())
    v_diff = float((v_out - v_mid).abs().max().item())
    assert unsolved_attn_max == 0.0 and leak == 0.0 and v_diff == 0.0, (
        f"Chicken-and-egg bystander leak: attn_max={unsolved_attn_max}, leak={leak}, v_diff={v_diff}"
    )
    return {"applicable": True, "unsolved_attn_max": unsolved_attn_max, "v_diff_unsolved": v_diff}


def _compute_pytrace_grad_survival_1_16(model: Any, s4_test_in: dict[str, Any]) -> float:
    """Measure S4 state-chain gradient survival ratio across silent steps (t=4 vs t=11)."""
    sub_x = s4_test_in["stream_tokens"][:16]
    sub_rm = s4_test_in["reset_mask"][:16]
    em = torch.tensor(s4_test_in["eval_mask"][:16], device=sub_x.device, dtype=torch.bool)
    tgt = torch.tensor(s4_test_in["targets"][:16], device=sub_x.device, dtype=torch.long)
    m_zero = torch.zeros(sub_x.shape[0], int(model.k_stages), device=sub_x.device)

    with torch.no_grad():
        v_raw, u_raw = model.encode_dual(sub_x)
        sf = model.step_features(u_raw)
    v_seq = v_raw.detach().requires_grad_(True)
    v_prev = v_seq[:, 0]
    v_hats = []
    c_cb, p_cb = sf.get("c_cb"), sf.get("p_cb")
    for t in range(sub_x.shape[1]):
        v_in = v_seq[:, t] if t < 5 else v_prev
        v0_t = torch.bmm(sf["a0"][:, t], v_in.unsqueeze(-1)).squeeze(-1)
        if isinstance(model, AffineMonoidNapkinModel):
            vh_t, _ = model.apply_monoid_and_jacobian(
                v0_t, sf["alpha"][:, t], sf["erase_g"][:, t], sf["p_anc"][:, t], m_zero, sf["gens"], compute_jac=False
            )
        else:
            vh_t, _ = model.apply_monoid_and_jacobian(
                v0_t, sf["alpha"][:, t], sf["erase_g"][:, t], sf["p_anc"][:, t], m_zero, sf["gens"],
                c_cb=c_cb[:, t] if c_cb is not None else None,
                p_cb=p_cb[:, t] if p_cb is not None else None,
                compute_jac=False,
            )
        v_hats.append(vh_t)
        v_prev = vh_t
    v_hat = torch.stack(v_hats, dim=1)
    lg = model.forward_kv_head(v_hat, sub_rm, model_readout_logits(model, v_hat))
    F.cross_entropy(lg[em], tgt[em]).backward()
    gv = v_seq.grad
    if gv is None:
        return 0.0
    g4 = float(torch.linalg.vector_norm(gv[:, 4]).item())
    gl = float(torch.linalg.vector_norm(gv[:, 11]).item())
    return float(g4 / max(gl, 1e-8))


def _verify_theta_q_grad_nonzero(model: Any, s1_split: Any, dev: torch.device) -> float:
    """Verify theta_q receives strictly non-zero live gradient on causal Riccati rollout."""
    if not getattr(model, "use_riccati", False):
        return 0.0
    inp = prepare_stress_inputs(s1_split, dev)
    xb = inp["stream_tokens"][:16]
    rmb = inp["reset_mask"][:16]
    hob = torch.tensor((s1_split.stream_tokens[:16] == 5).any(axis=-1), dtype=torch.bool, device=dev)
    yb = torch.tensor(s1_split.targets[:16], dtype=torch.long, device=dev)
    em = torch.tensor(s1_split.eval_mask[:16], dtype=torch.bool, device=dev)
    was_req = model.theta_q.requires_grad
    model.theta_q.requires_grad_(True)
    model.theta_q.grad = None
    v_seq, u_seq = model.encode_dual(xb)
    sf = model.step_features(u_seq)
    loss = _differentiable_riccati_rollout_loss(model, v_seq, sf, rmb, hob, yb, em, max_b=16, max_steps=8)
    loss.backward()
    g_val = float(model.theta_q.grad.abs().item()) if model.theta_q.grad is not None else 0.0
    model.theta_q.grad = None
    model.theta_q.requires_grad_(was_req)
    assert g_val > 0.0, f"theta_q.grad == 0.0 on Riccati arm!"
    return g_val


def _compute_s4_silent_trajectory_1_16(
    model: Any,
    v_hat_seq: torch.Tensor,
    s4_te_sp: Any,
    s4_logits: np.ndarray,
    dev: torch.device,
    v_seq_obs: torch.Tensor | None = None,
) -> list[dict[str, Any]]:
    """Measure dt=0..11 state_norm, eff_rank, cos_align, & subspace_closure_residual on S4 test."""
    w_basis = get_readout_basis(model).to(device=dev, dtype=torch.float32)  # [8, 32]
    proto = F.normalize(w_basis, p=2, dim=-1, eps=1e-6)
    q_orth, _ = torch.linalg.qr(w_basis.T)  # [32, 8] orthonormal basis for span(P_state)
    proj_p = q_orth @ q_orth.T

    curve: list[dict[str, Any]] = []
    for dt in range(12):
        t_abs = 4 + dt
        if t_abs >= s4_te_sp.valid_mask.shape[1]:
            break
        vm = torch.tensor(s4_te_sp.valid_mask[:, t_abs], device=dev, dtype=torch.bool)
        if int(vm.sum().item()) < 4:
            continue
        vh = v_hat_seq[vm, t_abs]
        norms = torch.linalg.vector_norm(vh, dim=-1)
        vn = F.normalize(vh, p=2, dim=-1, eps=1e-6)
        cos_align = float(torch.matmul(vn, proto.T).max(dim=-1).values.mean().item())
        res_vec = vh - vh @ proj_p
        res_ratio = float((torch.linalg.vector_norm(res_vec, dim=-1) / norms.clamp_min(1e-6)).mean().item())

        eobs_res_ratio = 0.0
        if v_seq_obs is not None:
            vo = v_seq_obs[vm, t_abs]
            vo_norms = torch.linalg.vector_norm(vo, dim=-1).clamp_min(1e-6)
            vo_res = vo - vo @ proj_p
            eobs_res_ratio = float((torch.linalg.vector_norm(vo_res, dim=-1) / vo_norms).mean().item())

        y_t = s4_te_sp.targets[vm.cpu().numpy(), t_abs]
        preds_t = s4_logits[vm.cpu().numpy(), t_abs].argmax(axis=-1)
        acc_t = float((preds_t == y_t).mean())
        curve.append({
            "dt": int(dt),
            "t_abs": int(t_abs),
            "n_valid": int(vm.sum().item()),
            "state_norm": float(norms.mean().item()),
            "eff_rank": _effective_rank(vh),
            "cos_align": cos_align,
            "subspace_closure_residual": res_ratio,
            "eobs_subspace_closure_residual": eobs_res_ratio,
            "readout_acc": acc_t,
        })
    return curve


def run_seed_1_16_core(seed: int, repeat: bool = False, device: str = "cuda:0") -> dict[str, Any]:
    """Execute Stage 1.16:1 & 1.16:2 for one seed (G0..G6, Val-only selection, zero-leakage checks)."""
    from imm_v1_16_core.pool_jobs import gate_sha256, load_gates

    configure_determinism(seed)
    dev = set_device(device)
    gates = load_gates()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    suite = build_stress_suite(seed)
    val_in = {sk: prepare_stress_inputs(suite[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}

    models_by_arm, qout_by_arm, build_info = load_or_build_v116_models(seed, repeat, gates, dev)

    # Anti-cheat audits across ALL G0..G6
    future_peek_max = 0.0
    scramble_max = 0.0
    byte_audits: dict[str, Any] = {}
    chicken_egg_audits: dict[str, Any] = {}
    for arm in ARMS_1_16:
        m = models_by_arm[arm]
        qo = qout_by_arm[arm]
        byte_audits[arm] = _verify_o1_bytes_all_lengths(m, qo, arm, gates, dev, seed=seed)
        chicken_egg_audits[arm] = _verify_chicken_and_egg_synthetic(m, float(gates["gamma_prior"]), dev)

        for sk, tp in (("S1", 10), ("S2", 6)):
            x0, rm0 = test_in[sk]["stream_tokens"][:8], test_in[sk]["reset_mask"][:8]
            xp = x0.clone()
            xp[:, tp, :] = 1
            l_ref = run_o1_cabinet_1_16(m, x0, rm0, qo, arm, gates)["logits"]
            l_prt = run_o1_cabinet_1_16(m, xp, rm0, qo, arm, gates)["logits"]
            l_rep = run_o1_cabinet_1_16(m, x0, rm0, qo, arm, gates)["logits"]
            future_peek_max = max(future_peek_max, float(np.max(np.abs(l_ref[:, :tp] - l_prt[:, :tp]))))
            scramble_max = max(scramble_max, float(np.max(np.abs(l_ref - l_rep))))

    assert future_peek_max <= float(gates["future_peek_max"]), f"Future peek violated: {future_peek_max}"
    assert scramble_max == float(gates["y_test_scramble_gap_exact"]), f"Scramble/repeat violated: {scramble_max}"

    # Verify G0 matches standing N7 on S1..S4 test
    cfg_n7 = config_flags("N7", {"gamma": 0.3, "damping": 0.02, "n_iters": 3, "k_cab": 8})
    n7_ref_outs = {
        sk: run_o1_streaming_manager(
            models_by_arm["G0"], test_in[sk], qout_by_arm["G0"], cfg_n7,
            cache=precompute_trunk_cache(models_by_arm["G0"], test_in[sk]),
        )["logits"]
        for sk in ("S1", "S2", "S3", "S4")
    }
    n7_ref_comp = _composite_score(_slice_metrics_for_suite(suite, n7_ref_outs))

    # --- 1.16:1 Core Matrix G0..G6 on S1..S4 ---
    stage_1_16_1: dict[str, Any] = {}
    s4_step_curves: dict[str, list[dict[str, Any]]] = {}
    for arm in ARMS_1_16:
        m = models_by_arm[arm]
        qo = qout_by_arm[arm]
        val_outs = {sk: eval_split_arm(m, val_in[sk], qo, arm, gates) for sk in ("S1", "S2", "S3", "S4")}
        test_outs = {
            sk: eval_split_arm(m, test_in[sk], qo, arm, gates, return_traces=(sk == "S4"))
            for sk in ("S1", "S2", "S3", "S4")
        }
        s2_sw_in = {
            "stream_tokens": torch.tensor(suite["S2"]["test"].meta["swap_tokens"], dtype=torch.long, device=dev),
            "reset_mask": test_in["S2"]["reset_mask"],
        }
        s2_sw_out = eval_split_arm(m, s2_sw_in, qo, arm, gates)

        gsr = _compute_pytrace_grad_survival_1_16(m, test_in["S4"])

        xray = extract_stress_xray(
            suite["S1"]["test"], test_outs["S1"],
            suite["S2"]["test"], test_outs["S2"]["logits"], s2_sw_out["logits"],
            suite["S3"]["test"], test_outs["S3"]["logits"],
            suite["S4"]["test"], test_outs["S4"]["logits"],
            grad_survival_ratio=gsr,
        )
        xray["post_flip_recovery_steps"] = _compute_post_flip_recovery_steps(suite["S1"]["test"], test_outs["S1"]["logits"])
        xray["o1_state_bytes"] = int(test_outs["S1"]["o1_state_bytes"])
        xray["cond_lambda_mean"] = float(np.mean([test_outs[sk]["cond_lambda_mean"] for sk in ("S1", "S2", "S3", "S4")]))
        xray["cond_lambda_max"] = float(np.max([test_outs[sk]["cond_lambda_max"] for sk in ("S1", "S2", "S3", "S4")]))
        xray["min_eig_lambda"] = float(np.min([test_outs[sk]["min_eig_lambda"] for sk in ("S1", "S2", "S3", "S4")]))
        xray["nan_inf_count"] = int(sum(test_outs[sk]["nan_inf_count"] for sk in ("S1", "S2", "S3", "S4")))
        xray["unsolved_cabinet_attn_leak_frac"] = float(
            np.max([test_outs[sk]["unsolved_cabinet_attn_leak_frac"] for sk in ("S1", "S2", "S3", "S4")])
        )
        xray["mode_entropy_mean"] = float(np.mean([test_outs[sk]["mode_entropy_mean"] for sk in ("S1", "S2", "S3", "S4")]))
        xray["v_obs_norm_mean"] = float(np.mean([test_outs[sk]["v_obs_norm_mean"] for sk in ("S1", "S2", "S3", "S4")]))
        xray["v_hat_norm_mean"] = float(np.mean([test_outs[sk]["v_hat_norm_mean"] for sk in ("S1", "S2", "S3", "S4")]))
        xray["ms_per_step"] = float(np.mean([test_outs[sk]["ms_per_step"] for sk in ("S1", "S2", "S3", "S4")]))
        if getattr(m, "use_riccati", False):
            xray["theta_q_value"] = float(m.theta_q.item())
            xray["riccati_q_learned"] = float(F.softplus(m.theta_q).item())
            xray["theta_q_grad_abs"] = _verify_theta_q_grad_nonzero(m, suite["S1"]["train"], dev)
        if getattr(m, "use_mid_xattn", False):
            xray["gamma_attn_value"] = float(m.gamma_attn.item())
        if arm in build_info["train_logs"]:
            tr_l = build_info["train_logs"][arm]
            xray["gamma_attn_grad_abs"] = float(tr_l.get("gamma_attn_grad_abs", 0.0))

        assert xray["unsolved_cabinet_attn_leak_frac"] == 0.0, f"{arm} leak_frac={xray['unsolved_cabinet_attn_leak_frac']}"
        assert xray["nan_inf_count"] == 0 and xray["min_eig_lambda"] > 0.0

        val_sl = _val_slices_from_outs(suite, val_outs)
        test_sl = _slice_metrics_for_suite(suite, {sk: test_outs[sk]["logits"] for sk in ("S1", "S2", "S3", "S4")})
        stage_1_16_1[arm] = {
            "arm": arm,
            "val_composite": _composite_score(val_sl),
            "test_composite": _composite_score(test_sl),
            "val_slices": val_sl,
            "test_slices": test_sl,
            "xray": xray,
            "params": build_info["params_by_arm"][arm],
        }
        s4_step_curves[arm] = _compute_s4_silent_trajectory_1_16(
            m,
            test_outs["S4"]["v_hat_seq"],
            suite["S4"]["test"],
            test_outs["S4"]["logits"],
            dev,
            v_seq_obs=test_outs["S4"].get("v_seq_obs"),
        )

    g0_comp = float(stage_1_16_1["G0"]["test_composite"])
    g0_n7_diff = abs(g0_comp - n7_ref_comp)
    assert g0_n7_diff < 1e-4, f"G0 vs N7 parity diff={g0_n7_diff}"

    # Reference baselines: 0p-Floors & 1.15 Bayes-Oracle on S1..S4 test
    floors = _eval_zero_param_floors(suite, dev)
    bayes_lg = {
        "S1": causal_bayes_s1(test_in["S1"]["stream_tokens"], test_in["S1"]["reset_mask"]),
        "S2": causal_bayes_s2(test_in["S2"]["stream_tokens"], test_in["S2"]["reset_mask"]),
        "S3": causal_bayes_s3(test_in["S3"]["stream_tokens"], test_in["S3"]["reset_mask"]),
        "S4": causal_bayes_s4(test_in["S4"]["stream_tokens"], test_in["S4"]["reset_mask"]),
    }
    bayes_sl = _slice_metrics_for_suite(suite, bayes_lg)
    bayes_ref = {
        "slices": bayes_sl,
        "test_composite": _composite_score(bayes_sl),
    }

    # Strict Val-only seed winner selection among G0..G6
    g_star = max(ARMS_1_16, key=lambda a: float(stage_1_16_1[a]["val_composite"]))
    seed_val_winner = {
        "arm": g_star,
        "val_composite": float(stage_1_16_1[g_star]["val_composite"]),
        "test_composite": float(stage_1_16_1[g_star]["test_composite"]),
        "test_diff_vs_g0": float(stage_1_16_1[g_star]["test_composite"] - g0_comp),
    }

    # --- 1.16:2 Long Silent PyTrace L_silent = [1, 2, 4, 8, 12, 24] & dt=0..11 X-Ray ---
    maj_lp, cond_lp = _train_zero_param_lps(suite, dev)
    rng_2c = np.random.default_rng(int(seed) * 1000003 + 11602)
    l_silent_results: dict[str, dict[str, float]] = {}
    for l_sil in gates["l_silent_sweep"]:
        sp_c = _build_2c_split(int(l_sil), 64, rng_2c)
        inp_c = prepare_stress_inputs(sp_c, dev)
        lg_maj, lg_am = _zero_param_preds(sp_c.stream_tokens, maj_lp, cond_lp)
        lg_bo = causal_bayes_s4(inp_c["stream_tokens"], inp_c["reset_mask"])
        row: dict[str, float] = {
            "0p-Majority": nll_acc_from_logits(lg_maj, sp_c.targets, mask=sp_c.eval_mask)["acc"],
            "0p-ActionMarginal": nll_acc_from_logits(lg_am, sp_c.targets, mask=sp_c.eval_mask)["acc"],
            "Bayes-Oracle": nll_acc_from_logits(lg_bo, sp_c.targets, mask=sp_c.eval_mask)["acc"],
        }
        for arm in ARMS_1_16:
            out_c = eval_split_arm(models_by_arm[arm], inp_c, qout_by_arm[arm], arm, gates)
            row[arm] = nll_acc_from_logits(out_c["logits"], sp_c.targets, mask=sp_c.eval_mask)["acc"]
        l_silent_results[str(int(l_sil))] = row

    peak_vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if dev.type == "cuda" else 0.0
    return {
        "stage": gates["stage"],
        "seed": int(seed),
        "repeat": bool(repeat),
        "gate_hash": gate_sha256(),
        "v112_ckpt_path": build_info["v112_ckpt_path"],
        "v116_ckpt_path": build_info["v116_ckpt_path"],
        "compute": device_report(),
        "public_beat_claim": False,
        "is_general_model": False,
        "future_peek_max": float(future_peek_max),
        "y_test_scramble_gap": float(scramble_max),
        "g0_n7_parity_diff": float(g0_n7_diff),
        "g1_jac_fd_diffs": build_info["g1_jac_diffs"],
        "o1_byte_audits": byte_audits,
        "chicken_and_egg_audits": chicken_egg_audits,
        "peak_vram_mib": round(peak_vram, 2),
        "wall_clock_s": float(time.perf_counter() - t0),
        "train_logs": build_info["train_logs"],
        "stage_1_16_1": stage_1_16_1,
        "baselines_ref": {"0p-Majority": floors["0p-Majority"], "0p-ActionMarginal": floors["0p-ActionMarginal"], "Bayes-Oracle": bayes_ref},
        "seed_val_winner": seed_val_winner,
        "stage_1_16_2": {
            "l_silent_sweep": l_silent_results,
            "s4_silent_trajectory": s4_step_curves,
        },
    }
