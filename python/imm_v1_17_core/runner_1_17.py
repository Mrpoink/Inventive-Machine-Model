"""Stage 1.17 Core Runner: 1.17:1 Zero-Scaffold Matrix (H0..H5) & 1.17:2 Long-Horizon Audits (2C, 2A, 2B)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.managers import extract_stress_xray
from imm_v1_11_1_stress.models import CausalTFRoPEFairModel, D_STATE, GatedDeltaNetFairModel, N_STATES
from imm_v1_11_1_stress.pool_jobs import load_gates as load_v111_gates
from imm_v1_11_1_stress.run_stress import _eval_zero_param_floors, _slice_metrics_for_suite
from imm_v1_11_1_stress.stats_utils import (
    assert_model_parity,
    bayescal_dir_logits,
    configure_determinism,
    device_report,
    fit_temperature_on_val,
    nll_acc_from_logits,
    set_device,
)
from imm_v1_11_1_stress.worlds_stress import TOK_OBS, VOCAB_SIZE, build_stress_suite, prepare_stress_inputs
from imm_v1_12_tournament.tournament import _composite_score, _val_slices_from_outs
from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel
from imm_v1_14_native.runner_1_14 import _compute_post_flip_recovery_steps
from imm_v1_15_diagnostics.ceiling_1_15_1 import causal_bayes_s1, causal_bayes_s2, causal_bayes_s3, causal_bayes_s4
from imm_v1_15_diagnostics.deadzone_1_15_3 import _effective_rank
from imm_v1_15_diagnostics.horizon_1_15_2 import (
    _build_2a_split,
    _build_2b_split,
    _build_2c_split,
    _chunked_seq_forward,
    _zero_param_preds,
)
from imm_v1_15_diagnostics.runner_1_15 import _freeze_eval, _train_zero_param_lps
from imm_v1_16_core.cabinets_1_16 import run_o1_cabinet_1_16
from imm_v1_17_core.cabinets_1_17 import (
    calibrate_qout_for_model,
    eval_split_arm,
    load_or_build_v117_models,
    run_o1_cabinet_1_17,
)
from imm_v1_17_core.models_1_17 import (
    ARMS_1_17,
    _differentiable_riccati_rollout_loss,
    build_arm_model,
    enforce_strict_fp32,
    get_readout_basis,
    load_h0_model,
    model_readout_logits,
)

__all__ = [
    "ARMS_1_17",
    "build_arm_model",
    "calibrate_qout_for_model",
    "load_h0_model",
    "load_or_build_v117_models",
    "run_o1_cabinet_1_17",
    "run_seed_1_17_core",
]

enforce_strict_fp32()

HORIZON_ARMS_1_17: tuple[str, ...] = ("H0", "H1", "H3", "H4", "H5")


def _extract_state_dict(ck_obj: Any) -> dict[str, Any]:
    if isinstance(ck_obj, dict) and "state_dict" in ck_obj:
        return ck_obj["state_dict"]
    return ck_obj


def _load_seq_rivals(
    seed: int,
    repeat: bool,
    gates: dict[str, Any],
    dev: torch.device,
) -> tuple[torch.nn.Module, torch.nn.Module, str]:
    ckpt_name = f"seed_{int(seed)}_repeat.pt" if repeat else f"seed_{int(seed)}.pt"
    v114_ckpt_path = Path(gates["v114_ckpt_dir"]) / ckpt_name
    if not v114_ckpt_path.exists():
        raise FileNotFoundError(f"Missing locked v1.14 checkpoint for seq rivals: {v114_ckpt_path}")

    v111_gates = load_v111_gates()
    ck14 = torch.load(v114_ckpt_path, map_location="cpu", weights_only=False)

    dn_model = GatedDeltaNetFairModel(VOCAB_SIZE, int(v111_gates["ff_trunk_seq"]), int(v111_gates["ff_dn"])).to(dev)
    dn_model.load_state_dict(_extract_state_dict(ck14["GatedDeltaNet-Fair"]))
    _freeze_eval(dn_model)

    tf_model = CausalTFRoPEFairModel(VOCAB_SIZE, int(v111_gates["ff_trunk_seq"]), int(v111_gates["ff_tf"])).to(dev)
    tf_model.load_state_dict(_extract_state_dict(ck14["CausalTF-RoPE-Fair"]))
    _freeze_eval(tf_model)

    for lbl, rmod in (("GatedDeltaNet-Fair", dn_model), ("CausalTF-RoPE-Fair", tf_model)):
        assert_model_parity(
            rmod,
            lbl,
            tuple(gates["param_band_non_emb"]),
            int(gates["min_d_ff"]),
            int(gates["min_d_ff_kv"]),
        )
    return dn_model, tf_model, str(v114_ckpt_path)


def _verify_o1_bytes_all_lengths(
    model: Any,
    qo: dict[str, Any],
    arm_name: str,
    gates: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    """Verify O(1) state bytes are invariant across T = (1, 12, 48, 512, 2048)."""
    lengths = (1, 12, 48, 512, 2048)
    sizes: dict[str, int] = {}
    for t_len in lengths:
        x = torch.randint(10, 50, (1, t_len, 16), device=dev)
        rm = torch.zeros((1, t_len), dtype=torch.bool, device=dev)
        out = run_o1_cabinet_1_17(model, x, rm, qo, arm_name, gates, check_spd_steps=False)
        sizes[f"T{t_len}"] = int(out["o1_state_bytes"])
    diff = max(sizes.values()) - min(sizes.values())
    assert diff == int(gates.get("o1_byte_diff_exact", 0)), f"{arm_name} non-O(1) bytes: {sizes}"
    return {"sizes": sizes, "byte_diff": int(diff), "invariant": diff == 0}


def _compute_pytrace_grad_survival_1_17(model: Any, s4_test_in: dict[str, Any]) -> float:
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
                v0_t,
                sf["alpha"][:, t],
                sf["erase_g"][:, t],
                sf["p_anc"][:, t],
                m_zero,
                sf["gens"],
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


def _verify_theta_q_grad_nonzero(model: Any, s1_split: Any, dev: torch.device) -> list[float]:
    """Verify every coordinate of theta_q receives strictly non-zero live gradient on vector-Riccati rollout."""
    if not getattr(model, "use_vec_riccati", False):
        return []
    inp = prepare_stress_inputs(s1_split, dev)
    xb = inp["stream_tokens"][:16]
    rmb = inp["reset_mask"][:16]
    hob = torch.tensor((s1_split.stream_tokens[:16] == TOK_OBS).any(axis=-1), dtype=torch.bool, device=dev)
    yb = torch.tensor(s1_split.targets[:16], dtype=torch.long, device=dev)
    em = torch.tensor(s1_split.eval_mask[:16], dtype=torch.bool, device=dev)
    was_req = model.theta_q.requires_grad
    model.theta_q.requires_grad_(True)
    model.theta_q.grad = None
    v_seq, u_seq = model.encode_dual(xb)
    sf = model.step_features(u_seq)
    loss = _differentiable_riccati_rollout_loss(model, v_seq, sf, rmb, hob, yb, em, max_b=16, max_steps=12)
    loss.backward()
    g_vec = model.theta_q.grad.detach().abs() if model.theta_q.grad is not None else torch.zeros_like(model.theta_q)
    g_list = [float(x) for x in g_vec.cpu().tolist()]
    model.theta_q.grad = None
    model.theta_q.requires_grad_(was_req)
    assert all(gv > 0.0 for gv in g_list), f"Zero coordinate in theta_q.grad: {g_list}"
    return g_list


def _compute_s4_silent_trajectory_1_17(
    model: Any,
    v_hat_seq: torch.Tensor,
    s4_te_sp: Any,
    s4_logits: np.ndarray,
    dev: torch.device,
    v_seq_obs: torch.Tensor | None = None,
) -> list[dict[str, Any]]:
    """Measure dt=0..11 state_norm, eff_rank, cos_align, & readout_acc on S4 test."""
    w_basis = get_readout_basis(model).to(device=dev, dtype=torch.float32)
    proto = F.normalize(w_basis, p=2, dim=-1, eps=1e-6)
    q_orth, _ = torch.linalg.qr(w_basis.T)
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


def run_seed_1_17_core(seed: int, repeat: bool = False, device: str = "cuda:0") -> dict[str, Any]:
    """Execute Stage 1.17:1 (H0..H5 core matrix) & 1.17:2 (2C, 2A, 2B scaling audits) for one seed."""
    from imm_v1_17_core.pool_jobs import gate_sha256, load_gates

    enforce_strict_fp32()
    configure_determinism(seed)
    enforce_strict_fp32()
    dev = set_device(device)
    enforce_strict_fp32()
    gates = load_gates()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    suite = build_stress_suite(seed)
    val_in = {sk: prepare_stress_inputs(suite[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}

    models_by_arm, qout_by_arm, build_info = load_or_build_v117_models(seed, repeat, gates, dev)
    dn_model, tf_model, v114_ckpt_path = _load_seq_rivals(seed, repeat, gates, dev)

    # Anti-cheat audits across ALL H0..H5
    future_peek_max = 0.0
    scramble_max = 0.0
    byte_audits: dict[str, Any] = {}
    for arm in ARMS_1_17:
        m = models_by_arm[arm]
        qo = qout_by_arm[arm]
        byte_audits[arm] = _verify_o1_bytes_all_lengths(m, qo, arm, gates, dev)

        for sk, tp in (("S1", 10), ("S2", 6)):
            x0, rm0 = test_in[sk]["stream_tokens"][:8], test_in[sk]["reset_mask"][:8]
            xp = x0.clone()
            xp[:, tp, :] = 1
            l_ref = run_o1_cabinet_1_17(m, x0, rm0, qo, arm, gates)["logits"]
            l_prt = run_o1_cabinet_1_17(m, xp, rm0, qo, arm, gates)["logits"]
            l_rep = run_o1_cabinet_1_17(m, x0, rm0, qo, arm, gates)["logits"]
            future_peek_max = max(future_peek_max, float(np.max(np.abs(l_ref[:, :tp] - l_prt[:, :tp]))))
            scramble_max = max(scramble_max, float(np.max(np.abs(l_ref - l_rep))))

    assert future_peek_max <= float(gates["future_peek_max"]), f"Future peek violated: {future_peek_max}"
    assert scramble_max == float(gates["y_test_scramble_gap_exact"]), f"Scramble/repeat violated: {scramble_max}"

    # Verify H0 matches v1.16 G0 bit-exact on S1..S4 Test
    g0_ref_outs = {
        sk: run_o1_cabinet_1_16(
            models_by_arm["H0"],
            test_in[sk]["stream_tokens"],
            test_in[sk]["reset_mask"],
            qout_by_arm["H0"],
            "G0",
            gates,
        )["logits"]
        for sk in ("S1", "S2", "S3", "S4")
    }
    g0_ref_comp = _composite_score(_slice_metrics_for_suite(suite, g0_ref_outs))

    # --- 1.17:1 Core Matrix H0..H5 on S1..S4 ---
    stage_1_17_1: dict[str, Any] = {}
    s4_step_curves: dict[str, list[dict[str, Any]]] = {}
    h0_logit_diff_vs_g0 = 0.0
    for arm in ARMS_1_17:
        m = models_by_arm[arm]
        qo = qout_by_arm[arm]
        val_outs = {sk: eval_split_arm(m, val_in[sk], qo, arm, gates) for sk in ("S1", "S2", "S3", "S4")}
        test_outs = {
            sk: eval_split_arm(m, test_in[sk], qo, arm, gates, return_traces=(sk == "S4"))
            for sk in ("S1", "S2", "S3", "S4")
        }
        if arm == "H0":
            for sk in ("S1", "S2", "S3", "S4"):
                h0_logit_diff_vs_g0 = max(
                    h0_logit_diff_vs_g0,
                    float(np.max(np.abs(test_outs[sk]["logits"] - g0_ref_outs[sk]))),
                )

        s2_sw_in = {
            "stream_tokens": torch.tensor(suite["S2"]["test"].meta["swap_tokens"], dtype=torch.long, device=dev),
            "reset_mask": test_in["S2"]["reset_mask"],
        }
        s2_sw_out = eval_split_arm(m, s2_sw_in, qo, arm, gates)

        gsr = _compute_pytrace_grad_survival_1_17(m, test_in["S4"])
        xray = extract_stress_xray(
            suite["S1"]["test"],
            test_outs["S1"],
            suite["S2"]["test"],
            test_outs["S2"]["logits"],
            s2_sw_out["logits"],
            suite["S3"]["test"],
            test_outs["S3"]["logits"],
            suite["S4"]["test"],
            test_outs["S4"]["logits"],
            grad_survival_ratio=gsr,
        )
        xray["post_flip_recovery_steps"] = _compute_post_flip_recovery_steps(
            suite["S1"]["test"], test_outs["S1"]["logits"]
        )
        xray["o1_state_bytes"] = int(test_outs["S1"]["o1_state_bytes"])
        xray["cond_lambda_mean"] = float(np.mean([test_outs[sk]["cond_lambda_mean"] for sk in ("S1", "S2", "S3", "S4")]))
        xray["cond_lambda_max"] = float(np.max([test_outs[sk]["cond_lambda_max"] for sk in ("S1", "S2", "S3", "S4")]))
        xray["min_eig_lambda"] = float(np.min([test_outs[sk]["min_eig_lambda"] for sk in ("S1", "S2", "S3", "S4")]))
        xray["min_eig_lam_eff"] = float(np.min([test_outs[sk]["min_eig_lam_eff"] for sk in ("S1", "S2", "S3", "S4")]))
        xray["s3_min_eig_lam_eff"] = float(test_outs["S3"]["min_eig_lam_eff"])
        xray["nan_inf_count"] = int(sum(test_outs[sk]["nan_inf_count"] for sk in ("S1", "S2", "S3", "S4")))
        xray["v_obs_norm_mean"] = float(np.mean([test_outs[sk]["v_obs_norm_mean"] for sk in ("S1", "S2", "S3", "S4")]))
        xray["v_hat_norm_mean"] = float(np.mean([test_outs[sk]["v_hat_norm_mean"] for sk in ("S1", "S2", "S3", "S4")]))
        xray["ms_per_step"] = float(np.mean([test_outs[sk]["ms_per_step"] for sk in ("S1", "S2", "S3", "S4")]))
        if getattr(m, "use_vec_riccati", False):
            xray["theta_q_value"] = [float(x) for x in m.theta_q.detach().cpu().tolist()]
            xray["q_vec_learned"] = [float(x) for x in F.softplus(m.theta_q).detach().cpu().tolist()]
            g_list = _verify_theta_q_grad_nonzero(m, suite["S1"]["train"], dev)
            xray["theta_q_grad_abs"] = g_list
            xray["theta_q_grad_min"] = float(min(g_list))
        if getattr(m, "use_mid_xattn", False):
            xray["gamma_attn_value"] = float(m.gamma_attn.item())
        if arm in build_info["train_logs"]:
            tr_l = build_info["train_logs"][arm]
            if tr_l.get("gamma_attn_grad_abs") is not None:
                xray["gamma_attn_grad_abs"] = float(tr_l["gamma_attn_grad_abs"])

        assert xray["nan_inf_count"] == 0 and xray["min_eig_lambda"] > 0.0
        if arm != "H0":
            assert xray["min_eig_lam_eff"] > 0.0, f"{arm} min_eig_lam_eff={xray['min_eig_lam_eff']}"

        val_sl = _val_slices_from_outs(suite, val_outs)
        test_sl = _slice_metrics_for_suite(suite, {sk: test_outs[sk]["logits"] for sk in ("S1", "S2", "S3", "S4")})
        stage_1_17_1[arm] = {
            "arm": arm,
            "val_composite": _composite_score(val_sl),
            "test_composite": _composite_score(test_sl),
            "val_slices": val_sl,
            "test_slices": test_sl,
            "xray": xray,
            "params": build_info["params_by_arm"][arm],
        }
        s4_step_curves[arm] = _compute_s4_silent_trajectory_1_17(
            m,
            test_outs["S4"]["v_hat_seq"],
            suite["S4"]["test"],
            test_outs["S4"]["logits"],
            dev,
            v_seq_obs=test_outs["S4"].get("v_seq_obs"),
        )

    h0_comp = float(stage_1_17_1["H0"]["test_composite"])
    g0_n7_diff = max(abs(h0_comp - g0_ref_comp), h0_logit_diff_vs_g0)
    assert g0_n7_diff == 0.0 or g0_n7_diff < 1e-6, f"H0 vs v1.16 G0 parity diff={g0_n7_diff}"

    # Reference baselines: 0p-Floors, Bayes-Oracle, & Val-calibrated GatedDeltaNet-Fair / CausalTF-RoPE-Fair
    floors = _eval_zero_param_floors(suite, dev)
    bayes_lg = {
        "S1": causal_bayes_s1(test_in["S1"]["stream_tokens"], test_in["S1"]["reset_mask"]),
        "S2": causal_bayes_s2(test_in["S2"]["stream_tokens"], test_in["S2"]["reset_mask"]),
        "S3": causal_bayes_s3(test_in["S3"]["stream_tokens"], test_in["S3"]["reset_mask"]),
        "S4": causal_bayes_s4(test_in["S4"]["stream_tokens"], test_in["S4"]["reset_mask"]),
    }
    bayes_sl = _slice_metrics_for_suite(suite, bayes_lg)
    baselines_ref: dict[str, Any] = {
        "0p-Majority": floors["0p-Majority"],
        "0p-ActionMarginal": floors["0p-ActionMarginal"],
        "Bayes-Oracle": {"slices": bayes_sl, "test_composite": _composite_score(bayes_sl)},
    }
    t_grid = list(gates.get("t_grid", [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]))
    seq_t_vals: dict[str, float] = {}
    with torch.no_grad():
        val_tg = np.concatenate(
            [val_in[sk]["targets"][val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0
        )
        for rname, rmod in (("GatedDeltaNet-Fair", dn_model), ("CausalTF-RoPE-Fair", tf_model)):
            val_lg = np.concatenate(
                [
                    rmod.forward_stream(val_in[sk]["stream_tokens"], val_in[sk]["reset_mask"])
                    .cpu()
                    .numpy()[val_in[sk]["eval_mask"]]
                    for sk in ("S1", "S2", "S3", "S4")
                ],
                axis=0,
            )
            t_star, _ = fit_temperature_on_val(val_lg, val_tg, t_grid)
            seq_t_vals[rname] = float(t_star)
            r_test_lg = {
                sk: bayescal_dir_logits(
                    rmod.forward_stream(test_in[sk]["stream_tokens"], test_in[sk]["reset_mask"]).cpu().numpy(),
                    t_val=float(t_star),
                    kappa=0.0,
                    dir_var=np.zeros(test_in[sk]["targets"].shape),
                )
                for sk in ("S1", "S2", "S3", "S4")
            }
            r_sl = _slice_metrics_for_suite(suite, r_test_lg)
            baselines_ref[rname] = {
                "slices": r_sl,
                "test_composite": _composite_score(r_sl),
                "t_val": float(t_star),
            }

    # Strict Val-only seed winner selection among H0..H5
    h_star = max(ARMS_1_17, key=lambda a: float(stage_1_17_1[a]["val_composite"]))
    seed_val_winner = {
        "arm": h_star,
        "val_composite": float(stage_1_17_1[h_star]["val_composite"]),
        "test_composite": float(stage_1_17_1[h_star]["test_composite"]),
        "test_diff_vs_h0": float(stage_1_17_1[h_star]["test_composite"] - h0_comp),
    }

    # --- 1.17:2 Long-Horizon Audits: 2C (L_silent=1..24), 2A (T=32..2048), & 2B (H=4..32) ---
    maj_lp, cond_lp = _train_zero_param_lps(suite, dev)
    rng_2c = np.random.default_rng(int(seed) * 1000003 + 11702)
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
        for arm in ARMS_1_17:
            out_c = eval_split_arm(models_by_arm[arm], inp_c, qout_by_arm[arm], arm, gates)
            row[arm] = nll_acc_from_logits(out_c["logits"], sp_c.targets, mask=sp_c.eval_mask)["acc"]
        l_silent_results[str(int(l_sil))] = row

    # 2A: T = 32, 128, 512, 2048 on H0, H1, H3, H4, H5, GatedDeltaNet-Fair, CausalTF-RoPE-Fair, 0p-*, Bayes-Oracle
    rng_2ab = np.random.default_rng(int(seed) * 1000003 + 11703)
    t_sweep = [int(t) for t in gates.get("t_sweep", [32, 128, 512, 2048])]
    h_sweep = [int(h) for h in gates.get("h_sweep", [4, 8, 16, 32])]
    n_2a = int(gates.get("n_2a", 24))
    n_2b = int(gates.get("n_2b", 48))

    res_2a: dict[str, Any] = {}
    bytes_by_arm: dict[str, list[int]] = {arm: [] for arm in HORIZON_ARMS_1_17}
    for t_len in t_sweep:
        sp = _build_2a_split(t_len, n_2a, rng_2ab)
        inp = prepare_stress_inputs(sp, device)
        tok_ref = inp["stream_tokens"].clone()
        rm_ref = inp["reset_mask"].clone()

        lg_maj, lg_am = _zero_param_preds(tok_ref.cpu().numpy(), maj_lp, cond_lp)
        lg_ctf = bayescal_dir_logits(
            _chunked_seq_forward(tf_model, tok_ref, rm_ref, chunk_b=8),
            t_val=seq_t_vals["CausalTF-RoPE-Fair"],
            kappa=0.0,
            dir_var=np.zeros(sp.targets.shape),
        )
        lg_gdn = bayescal_dir_logits(
            _chunked_seq_forward(dn_model, tok_ref, rm_ref, chunk_b=8),
            t_val=seq_t_vals["GatedDeltaNet-Fair"],
            kappa=0.0,
            dir_var=np.zeros(sp.targets.shape),
        )
        lg_bay = causal_bayes_s1(tok_ref, rm_ref, k_drawers=8)

        fq_m = np.zeros_like(sp.eval_mask)
        fq_m[:, (3 * t_len) // 4 :] = True

        arms_metrics_2a: dict[str, Any] = {}
        for an, lg in (
            ("0p-Majority", lg_maj),
            ("0p-ActionMarginal", lg_am),
            ("CausalTF-RoPE-Fair", lg_ctf),
            ("GatedDeltaNet-Fair", lg_gdn),
            ("Bayes-Oracle", lg_bay),
        ):
            arms_metrics_2a[an] = {
                "all_acc": nll_acc_from_logits(lg, sp.targets, mask=sp.eval_mask)["acc"],
                "final_quarter_acc": nll_acc_from_logits(lg, sp.targets, mask=fq_m)["acc"],
            }

        arm_diags_2a: dict[str, Any] = {}
        for arm in HORIZON_ARMS_1_17:
            assert torch.equal(inp["stream_tokens"], tok_ref)
            o_arm = run_o1_cabinet_1_17(
                models_by_arm[arm], tok_ref, rm_ref, qout_by_arm[arm], arm, gates, check_spd_steps=True
            )
            assert int(o_arm["nan_inf_count"]) == 0 and float(o_arm["min_eig_lambda"]) > 0.0
            if arm != "H0":
                assert float(o_arm["min_eig_lam_eff"]) > 0.0, f"{arm} 2B_H{h_hops} min_eig_lam_eff={o_arm['min_eig_lam_eff']}"
            lg_a = np.asarray(o_arm["logits"], dtype=np.float64)
            arms_metrics_2a[arm] = {
                "all_acc": nll_acc_from_logits(lg_a, sp.targets, mask=sp.eval_mask)["acc"],
                "final_quarter_acc": nll_acc_from_logits(lg_a, sp.targets, mask=fq_m)["acc"],
                "cond_lambda_mean": float(o_arm["cond_lambda_mean"]),
                "cond_lambda_max": float(o_arm["cond_lambda_max"]),
                "min_eig_lambda": float(o_arm["min_eig_lambda"]),
                "min_eig_lam_eff": float(o_arm["min_eig_lam_eff"]),
                "nan_inf_count": int(o_arm["nan_inf_count"]),
            }
            sb = int(o_arm["o1_state_bytes"])
            bytes_by_arm[arm].append(sb)
            arm_diags_2a[arm] = {
                "o1_state_bytes": sb,
                "cond_lambda_mean": float(o_arm["cond_lambda_mean"]),
                "cond_lambda_max": float(o_arm["cond_lambda_max"]),
                "min_eig_lambda": float(o_arm["min_eig_lambda"]),
                "min_eig_lam_eff": float(o_arm["min_eig_lam_eff"]),
                "nan_inf_count": int(o_arm["nan_inf_count"]),
                "ms_per_step": float(o_arm["ms_per_step"]),
            }
        res_2a[str(t_len)] = {"arms": arms_metrics_2a, "diagnostics": arm_diags_2a}

    # 2B: H = 4, 8, 16, 32 on H0, H1, H3, H4, H5, GatedDeltaNet-Fair, CausalTF-RoPE-Fair, 0p-*, Bayes-Oracle
    res_2b: dict[str, Any] = {}
    for h_hops in h_sweep:
        sp = _build_2b_split(h_hops, n_2b, rng_2ab)
        inp = prepare_stress_inputs(sp, dev)
        tok_ref = inp["stream_tokens"].clone()
        rm_ref = inp["reset_mask"].clone()

        lg_maj, lg_am = _zero_param_preds(tok_ref.cpu().numpy(), maj_lp, cond_lp)
        lg_ctf = bayescal_dir_logits(
            _chunked_seq_forward(tf_model, tok_ref, rm_ref, chunk_b=16),
            t_val=seq_t_vals["CausalTF-RoPE-Fair"],
            kappa=0.0,
            dir_var=np.zeros(sp.targets.shape),
        )
        lg_gdn = bayescal_dir_logits(
            _chunked_seq_forward(dn_model, tok_ref, rm_ref, chunk_b=16),
            t_val=seq_t_vals["GatedDeltaNet-Fair"],
            kappa=0.0,
            dir_var=np.zeros(sp.targets.shape),
        )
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
        for arm in HORIZON_ARMS_1_17:
            o_arm = run_o1_cabinet_1_17(
                models_by_arm[arm], tok_ref, rm_ref, qout_by_arm[arm], arm, gates, check_spd_steps=True
            )
            assert int(o_arm["nan_inf_count"]) == 0 and float(o_arm["min_eig_lambda"]) > 0.0
            if arm != "H0":
                assert float(o_arm["min_eig_lam_eff"]) > 0.0, f"{arm} 2B_H{h_hops} min_eig_lam_eff={o_arm['min_eig_lam_eff']}"
            lg_a = np.asarray(o_arm["logits"], dtype=np.float64)
            arms_metrics_2b[arm] = {
                "all_acc": nll_acc_from_logits(lg_a, sp.targets, mask=sp.eval_mask)["acc"],
                "core_acc": nll_acc_from_logits(lg_a, sp.targets, mask=sp.meta["core_mask"])["acc"],
                "ctx_acc": nll_acc_from_logits(lg_a, sp.targets, mask=sp.meta["ctx_mask"])["acc"],
                "cond_lambda_mean": float(o_arm["cond_lambda_mean"]),
                "cond_lambda_max": float(o_arm["cond_lambda_max"]),
                "min_eig_lambda": float(o_arm["min_eig_lambda"]),
                "min_eig_lam_eff": float(o_arm["min_eig_lam_eff"]),
                "nan_inf_count": int(o_arm["nan_inf_count"]),
            }
            sb = int(o_arm["o1_state_bytes"])
            bytes_by_arm[arm].append(sb)
            arm_diags_2b[arm] = {
                "o1_state_bytes": sb,
                "cond_lambda_mean": float(o_arm["cond_lambda_mean"]),
                "cond_lambda_max": float(o_arm["cond_lambda_max"]),
                "min_eig_lambda": float(o_arm["min_eig_lambda"]),
                "min_eig_lam_eff": float(o_arm["min_eig_lam_eff"]),
                "nan_inf_count": int(o_arm["nan_inf_count"]),
                "ms_per_step": float(o_arm["ms_per_step"]),
            }
        res_2b[str(h_hops)] = {"arms": arms_metrics_2b, "diagnostics": arm_diags_2b}

    all_arms_2a = list(HORIZON_ARMS_1_17) + [
        "0p-Majority",
        "0p-ActionMarginal",
        "CausalTF-RoPE-Fair",
        "GatedDeltaNet-Fair",
        "Bayes-Oracle",
    ]
    slope_2048_512: dict[str, float] = {}
    if "2048" in res_2a and "512" in res_2a:
        for an in all_arms_2a:
            fq_2048 = float(res_2a["2048"]["arms"][an]["final_quarter_acc"])
            fq_512 = float(res_2a["512"]["arms"][an]["final_quarter_acc"])
            slope_2048_512[an] = float(fq_2048 - fq_512)

    o1_byte_audit_2ab: dict[str, Any] = {}
    for arm in HORIZON_ARMS_1_17:
        bvals = bytes_by_arm[arm]
        bdiff = int(max(bvals) - min(bvals)) if bvals else 0
        assert bdiff == 0, f"O(1) state byte mismatch for {arm}: {bvals}"
        o1_byte_audit_2ab[arm] = {
            "o1_state_bytes_by_t": {
                str(t_len): int(res_2a[str(t_len)]["diagnostics"][arm]["o1_state_bytes"]) for t_len in t_sweep
            },
            "byte_diff": bdiff,
        }

    peak_vram = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2)) if dev.type == "cuda" else 0.0
    return {
        "stage": gates["stage"],
        "seed": int(seed),
        "repeat": bool(repeat),
        "phase": "core",
        "gate_hash": gate_sha256(),
        "v112_ckpt_path": build_info["v112_ckpt_path"],
        "v114_ckpt_path": v114_ckpt_path,
        "v117_ckpt_path": build_info["v117_ckpt_path"],
        "compute": device_report(),
        "public_beat_claim": False,
        "is_general_model": False,
        "future_peek_max": float(future_peek_max),
        "y_test_scramble_gap": float(scramble_max),
        "g0_n7_parity_diff": float(g0_n7_diff),
        "h_jac_fd_diffs": build_info["h_jac_fd_diffs"],
        "o1_byte_audits": byte_audits,
        "peak_vram_mib": round(peak_vram, 2),
        "wall_clock_s": float(time.perf_counter() - t0),
        "train_logs": build_info["train_logs"],
        "stage_1_17_1": stage_1_17_1,
        "baselines_ref": baselines_ref,
        "seed_val_winner": seed_val_winner,
        "stage_1_17_2": {
            "l_silent_sweep": l_silent_results,
            "s4_silent_trajectory": s4_step_curves,
            "audit_2A_stream_length": res_2a,
            "audit_2B_hops": res_2b,
            "slope_2048_512": slope_2048_512,
            "o1_byte_audit_2ab": o1_byte_audit_2ab,
        },
    }
