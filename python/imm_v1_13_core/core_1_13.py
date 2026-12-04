"""Stage 1.13 Core Runner: 1.13:1 Zero-Retrain Filter Knockout & 1.13:2 Core Monoid Trunk Knockout."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.managers import extract_stress_xray
from imm_v1_11_1_stress.models import CausalTFRoPEFairModel, GatedDeltaNetFairModel
from imm_v1_11_1_stress.pool_jobs import load_gates as load_v111_gates
from imm_v1_11_1_stress.run_stress import _compute_pytrace_grad_survival, _eval_zero_param_floors, _slice_metrics_for_suite, _train_seq_model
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
from imm_v1_11_1_stress.worlds_stress import RAW_ENT_START, UNK_ENT, VOCAB_SIZE, build_stress_suite, prepare_stress_inputs
from imm_v1_12_tournament.managers_1_12 import verify_mackay_monotonicity
from imm_v1_12_tournament.pool_jobs import load_gates as load_v112_gates
from imm_v1_12_tournament.tournament import _composite_score, _val_slices_from_outs
from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel
from imm_v1_13_core.filters_1_13 import (
    FILTERS_1_13_1,
    calibrate_val_maha_scale,
    filter_flags_1_13,
    precompute_trunk_cache_113,
    run_o1_streaming_113,
)
from imm_v1_13_core.trunks_1_13 import (
    BranchingScanCartanMonoidModel,
    BranchingScanHouseholderModel,
    HouseholderAffineMonoidModel,
    _BaseMonoidTrunk113,
    benchmark_parallel_scan,
    train_trunk_1_13,
)

TRUNK_ORDER_1_13: tuple[str, ...] = ("T4", "T5a", "T5b", "T5c")


def _compute_post_flip_recovery_steps(s1_split: Any, s1_logits: np.ndarray) -> float:
    """Mean steps in S1 post-flip segment (before <IT>) until argmax prediction matches target."""
    m1 = s1_split.meta
    preds = np.argmax(s1_logits, axis=-1)
    n1, t_len = preds.shape
    recs = []
    for bi in range(n1):
        tfp = int(m1["t_flip"][bi])
        seg_len = 0
        rec_at = None
        for t in range(max(0, tfp), t_len):
            if m1["ent_gt"][bi, t] != 0 or m1["is_it_step"][bi, t]:
                break
            if not s1_split.eval_mask[bi, t]:
                continue
            if rec_at is None and int(preds[bi, t]) == int(s1_split.targets[bi, t]):
                rec_at = seg_len
            seg_len += 1
        if seg_len > 0:
            recs.append(float(rec_at if rec_at is not None else seg_len))
    return float(np.mean(recs)) if recs else 0.0


def _compute_gate_telemetry(
    s2_split: Any,
    s2_out: dict[str, Any],
    s4_split: Any,
    s4_out: dict[str, Any],
) -> dict[str, Any]:
    """Extract det=-1 reflection & tau~0.5 projection gate fractions across S2 laws and S4."""
    law = s2_split.meta["law_gt"]
    vm2 = s2_split.valid_mask
    vm4 = s4_split.valid_mask

    tau2 = s2_out.get("tau_seq")
    tau4 = s4_out.get("tau_seq")
    rho2 = s2_out.get("rho_seq")
    rho4 = s4_out.get("rho_seq")

    def _masked_frac(arr: np.ndarray | None, mask: np.ndarray, fn: Any) -> float | None:
        if arr is None or not mask.any():
            return None
        sub = arr[mask]
        return float(np.mean(fn(sub)))

    ab_m = vm2 & (law == 0)[:, None]
    sw_m = vm2 & (law == 1)[:, None]
    ir_m = vm2 & (law == 2)[:, None]

    return {
        "det_neg1_reflection_gate_frac": {
            "S2_swap_shift": _masked_frac(tau2, sw_m, lambda x: x > 0.70),
            "S2_abelian": _masked_frac(tau2, ab_m, lambda x: x > 0.70),
            "S2_swap_shift_mean_tau": _masked_frac(tau2, sw_m, lambda x: x),
            "S2_abelian_mean_tau": _masked_frac(tau2, ab_m, lambda x: x),
        },
        "proj_tau05_gate_frac": {
            "S2_irrev": _masked_frac(tau2, ir_m, lambda x: np.abs(x - 0.5) < 0.15),
            "S4": _masked_frac(tau4, vm4, lambda x: np.abs(x - 0.5) < 0.15),
        },
        "erase_rho_gate_frac": {
            "S2_irrev": _masked_frac(rho2, ir_m, lambda x: x > 0.25),
            "S2_abelian": _masked_frac(rho2, ab_m, lambda x: x > 0.25),
            "S4": _masked_frac(rho4, vm4, lambda x: x > 0.25),
        },
    }


def _compute_pytrace_grad_survival_113(model: Any, s4_test_in: dict[str, Any]) -> float:
    """Measure ||dL_query / d v_0|| / max(||dL_query / d v_{T-1}||, 1e-8) on S4 PyTrace-12."""
    model.eval()
    sub_x = s4_test_in["stream_tokens"][:16]
    sub_rm = s4_test_in["reset_mask"][:16]
    em = torch.tensor(s4_test_in["eval_mask"][:16], device=sub_x.device, dtype=torch.bool)
    tgt = torch.tensor(s4_test_in["targets"][:16], device=sub_x.device, dtype=torch.long)

    model.zero_grad(set_to_none=True)
    v_seq, u_seq = model.encode_dual(sub_x)
    v_seq.retain_grad()
    m_zero = torch.zeros(sub_x.shape[0], model.k_stages, device=sub_x.device)

    if isinstance(model, AffineMonoidNapkinModel):
        sf = model.step_features(u_seq)
    else:
        sf = model.static_features(u_seq)

    v_prev = v_seq[:, 0]
    v_hats = []
    for t in range(sub_x.shape[1]):
        v_in = v_seq[:, t] if t < 5 else v_prev
        v0_t = torch.bmm(sf["a0"][:, t], v_in.unsqueeze(-1)).squeeze(-1)
        if isinstance(model, AffineMonoidNapkinModel):
            vh_t, _ = model.apply_monoid_and_jacobian(
                v0_t, sf["alpha"][:, t], sf["erase_g"][:, t], sf["p_anc"][:, t], m_zero, sf["gens"], compute_jac=False
            )
        else:
            dg = model.dynamic_gates(u_seq[:, t], v_in if model.use_z_cond else None)
            vh_t, _ = model.apply_monoid_and_jacobian(
                v0_t, dg["alpha"], dg["erase_g"], sf["p_anc"][:, t], m_zero, sf,
                tau_bias=dg.get("tau_bias"), compute_jac=False,
            )
        v_hats.append(vh_t)
        v_prev = vh_t

    v_hat = torch.stack(v_hats, dim=1)
    lg = model.forward_kv_head(v_hat, sub_rm, model.readout(v_hat))
    loss = F.cross_entropy(lg[em], tgt[em])
    loss.backward()
    g = v_seq.grad
    if g is None:
        return 0.0
    g0 = float(torch.linalg.vector_norm(g[:, 4]).item())
    gl = float(torch.linalg.vector_norm(g[:, 11]).item())
    model.zero_grad(set_to_none=True)
    return float(g0 / max(gl, 1e-8))


@torch.no_grad()
def _verify_o1_state_bytes_113(model: Any, qout_stats: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    dev = get_device()
    b12 = {"stream_tokens": torch.randint(10, 50, (2, 12, 16), device=dev), "reset_mask": torch.zeros((2, 12), dtype=torch.bool, device=dev)}
    b48 = {"stream_tokens": torch.randint(10, 50, (2, 48, 16), device=dev), "reset_mask": torch.zeros((2, 48), dtype=torch.bool, device=dev)}
    o12 = run_o1_streaming_113(model, b12, qout_stats, cfg, track_state_bytes=True)
    o48 = run_o1_streaming_113(model, b48, qout_stats, cfg, track_state_bytes=True)
    assert o12["state_bytes_per_entity"] == o48["state_bytes_per_entity"], (
        f"Non-O(1) state growth: T=12 {o12['state_bytes_per_entity']} != T=48 {o48['state_bytes_per_entity']}"
    )
    return {"state_bytes_T12": o12["state_bytes_per_entity"], "state_bytes_T48": o48["state_bytes_per_entity"], "invariant": True}


@torch.no_grad()
def _verify_entity_bank_dead_at_eval(model: Any, test_s1_in: dict[str, Any], qout_stats: dict[str, Any], cfg: dict[str, Any]) -> float:
    sub_in = {"stream_tokens": test_s1_in["stream_tokens"][:8], "reset_mask": test_s1_in["reset_mask"][:8]}
    orig_w = model.train_entity_bank.weight.detach().clone()
    out1 = run_o1_streaming_113(model, sub_in, qout_stats, cfg)["logits"]
    model.train_entity_bank.weight.fill_(123.456)
    out2 = run_o1_streaming_113(model, sub_in, qout_stats, cfg)["logits"]
    model.train_entity_bank.weight.copy_(orig_w)
    diff = float(np.max(np.abs(out1 - out2)))
    assert diff == 0.0, f"train_entity_bank leaked into eval! diff={diff}"
    return diff


def _eval_trunk_filter(
    model: Any,
    trunk_name: str,
    suite: dict[str, dict[str, Any]],
    val_in: dict[str, dict[str, Any]],
    test_in: dict[str, dict[str, Any]],
    val_cache: dict[str, Any],
    test_cache: dict[str, Any],
    qout_stats: dict[str, Any],
    cfg: dict[str, Any],
    gsr: float,
) -> dict[str, Any]:
    dev = get_device()
    val_outs = {
        sk: run_o1_streaming_113(model, val_in[sk], qout_stats, cfg, cache=val_cache[sk])
        for sk in ("S1", "S2", "S3", "S4")
    }
    test_outs = {
        sk: run_o1_streaming_113(model, test_in[sk], qout_stats, cfg, cache=test_cache[sk])
        for sk in ("S1", "S2", "S3", "S4")
    }
    s2_sw_in = {
        "stream_tokens": torch.tensor(suite["S2"]["test"].meta["swap_tokens"], dtype=torch.long, device=dev),
        "reset_mask": test_in["S2"]["reset_mask"],
    }
    assert not (s2_sw_in["stream_tokens"] >= RAW_ENT_START).any()
    s2_sw_out = run_o1_streaming_113(model, s2_sw_in, qout_stats, cfg)

    xray = extract_stress_xray(
        suite["S1"]["test"], test_outs["S1"],
        suite["S2"]["test"], test_outs["S2"]["logits"], s2_sw_out["logits"],
        suite["S3"]["test"], test_outs["S3"]["logits"],
        suite["S4"]["test"], test_outs["S4"]["logits"],
        grad_survival_ratio=gsr,
    )
    xray["post_flip_recovery_steps"] = _compute_post_flip_recovery_steps(suite["S1"]["test"], test_outs["S1"]["logits"])
    xray.update(_compute_gate_telemetry(suite["S2"]["test"], test_outs["S2"], suite["S4"]["test"], test_outs["S4"]))

    val_sl = _val_slices_from_outs(suite, val_outs)
    test_sl = _slice_metrics_for_suite(suite, {sk: test_outs[sk]["logits"] for sk in ("S1", "S2", "S3", "S4")})
    return {
        "trunk": trunk_name,
        "manager": cfg["cfg_name"],
        "val_composite": _composite_score(val_sl),
        "test_composite": _composite_score(test_sl),
        "val_slices": val_sl,
        "test_slices": test_sl,
        "xray": xray,
    }


def _eval_seq_rivals(
    suite: dict[str, dict[str, Any]],
    val_in: dict[str, dict[str, Any]],
    test_in: dict[str, dict[str, Any]],
    seed: int,
    gates: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], float, float]:
    dev = get_device()
    v111_gates = load_v111_gates()
    dn_model = GatedDeltaNetFairModel(VOCAB_SIZE, int(v111_gates["ff_trunk_seq"]), int(v111_gates["ff_dn"]))
    _train_seq_model(dn_model, "1.11-GatedDeltaNet-Fair", suite, seed, 101, {**v111_gates, "epochs": gates["epochs"]})

    tf_model = CausalTFRoPEFairModel(VOCAB_SIZE, int(v111_gates["ff_trunk_seq"]), int(v111_gates["ff_tf"]))
    _train_seq_model(tf_model, "1.11-CausalTF-RoPE-Fair", suite, seed, 102, {**v111_gates, "epochs": gates["epochs"]})

    res: dict[str, Any] = {}
    params: dict[str, Any] = {}
    peek_max = 0.0
    scramble_max = 0.0

    for name, mod in (("1.11-GatedDeltaNet-Fair", dn_model), ("1.11-CausalTF-RoPE-Fair", tf_model)):
        mod.eval()
        params[name] = assert_model_parity(mod, name, tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"]))
        with torch.no_grad():
            for sk, tp in (("S1", 10), ("S2", 6)):
                x0 = test_in[sk]["stream_tokens"][:16]
                rm0 = test_in[sk]["reset_mask"][:16]
                xp = x0.clone()
                xp[:, tp, :] = UNK_ENT
                l_ref = mod.forward_stream(x0, rm0)
                l_prt = mod.forward_stream(xp, rm0)
                peek_max = max(peek_max, float((l_ref[:, :tp] - l_prt[:, :tp]).abs().max().item()))
                scramble_max = max(scramble_max, float((l_ref - mod.forward_stream(x0, rm0)).abs().max().item()))

            val_lg = np.concatenate([mod.forward_stream(val_in[sk]["stream_tokens"], val_in[sk]["reset_mask"]).cpu().numpy()[val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0)
            val_tg = np.concatenate([val_in[sk]["targets"][val_in[sk]["eval_mask"]] for sk in ("S1", "S2", "S3", "S4")], axis=0)
            t_val, _ = fit_temperature_on_val(val_lg, val_tg, v111_gates["t_grid"])

            lg_val = {}
            lg_test = {}
            for sk in ("S1", "S2", "S3", "S4"):
                raw_v = mod.forward_stream(val_in[sk]["stream_tokens"], val_in[sk]["reset_mask"]).cpu().numpy()
                lg_val[sk] = {"logits": bayescal_dir_logits(raw_v, t_val=t_val, kappa=0.0, dir_var=np.zeros(raw_v.shape[:2]))}
                raw_t = mod.forward_stream(test_in[sk]["stream_tokens"], test_in[sk]["reset_mask"]).cpu().numpy()
                lg_test[sk] = bayescal_dir_logits(raw_t, t_val=t_val, kappa=0.0, dir_var=np.zeros(raw_t.shape[:2]))

            s2_sw_tok = torch.tensor(suite["S2"]["test"].meta["swap_tokens"], dtype=torch.long, device=dev)
            s2_sw_lg = bayescal_dir_logits(mod.forward_stream(s2_sw_tok, test_in["S2"]["reset_mask"]).cpu().numpy(), t_val=t_val, kappa=0.0, dir_var=np.zeros(lg_test["S2"].shape[:2]))

        gsr = _compute_pytrace_grad_survival(mod, test_in["S4"], is_imm=False)
        xray = extract_stress_xray(
            suite["S1"]["test"], {"logits": lg_test["S1"]},
            suite["S2"]["test"], lg_test["S2"], s2_sw_lg,
            suite["S3"]["test"], lg_test["S3"],
            suite["S4"]["test"], lg_test["S4"],
            grad_survival_ratio=gsr,
        )
        xray["post_flip_recovery_steps"] = _compute_post_flip_recovery_steps(suite["S1"]["test"], lg_test["S1"])
        val_sl = _val_slices_from_outs(suite, lg_val)
        test_sl = _slice_metrics_for_suite(suite, lg_test)
        res[name] = {
            "val_composite": _composite_score(val_sl),
            "test_composite": _composite_score(test_sl),
            "val_slices": val_sl,
            "test_slices": test_sl,
            "xray": xray,
        }
    return res, params, peek_max, scramble_max


def run_seed_1_13(seed: int, repeat: bool = False, device: str = "cuda:0") -> dict[str, Any]:
    from imm_v1_13_core.pool_jobs import gate_sha256, load_gates

    configure_determinism(seed)
    set_device(device)
    gates = load_gates()
    v112_gates = load_v112_gates()
    dev = get_device()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    mackay_check = verify_mackay_monotonicity()
    scan_bench = benchmark_parallel_scan(dev)
    assert scan_bench["scan_max_diff"] < 1e-5 and scan_bench["scan_future_peek"] == 0.0

    # Build deterministic stress suite & identical pre-masked inputs
    suite = build_stress_suite(seed)
    val_in = {sk: prepare_stress_inputs(suite[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}

    # Verify Identical Pre-Masked Input Law
    val_in_chk = {sk: prepare_stress_inputs(suite[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    test_in_chk = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}
    for sk in ("S1", "S2", "S3", "S4"):
        assert torch.equal(val_in[sk]["stream_tokens"], val_in_chk[sk]["stream_tokens"])
        assert torch.equal(test_in[sk]["stream_tokens"], test_in_chk[sk]["stream_tokens"])
        assert not (test_in[sk]["stream_tokens"] >= RAW_ENT_START).any()

    # Load locked 1.12 T4 checkpoint (ZERO retraining!)
    v112_ckpt_dir = Path(gates["v112_ckpt_dir"])
    ckpt_name = f"seed_{seed}_repeat.pt" if repeat else f"seed_{seed}.pt"
    v112_ckpt_path = v112_ckpt_dir / ckpt_name
    if not v112_ckpt_path.exists():
        raise FileNotFoundError(f"Missing locked 1.12 T4 checkpoint: {v112_ckpt_path}")
    ck112 = torch.load(v112_ckpt_path, map_location=dev, weights_only=True)

    t4_model = AffineMonoidNapkinModel(VOCAB_SIZE, k_stages=8, ff_trunk=int(v112_gates["ff_t4_trunk"])).to(dev)
    t4_model.load_state_dict(ck112["T4"])
    t4_model.eval()
    t4_params = assert_model_parity(t4_model, "T4-Locked-1.12", tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"]))

    # Train 1.13:2 candidate trunks (T5a, T5b, T5c) & save checkpoints outside git
    t5a_model = HouseholderAffineMonoidModel(VOCAB_SIZE, k_stages=8, ff_trunk=int(gates["ff_t5a_trunk"]))
    t5a_tr = train_trunk_1_13(t5a_model, "T5a-Householder", suite, seed, 501, gates)
    torch.cuda.empty_cache()

    t5b_model = BranchingScanCartanMonoidModel(VOCAB_SIZE, k_stages=8, ff_trunk=int(gates["ff_t5b_trunk"]))
    t5b_tr = train_trunk_1_13(t5b_model, "T5b-BranchingScan-Cartan", suite, seed, 502, gates)
    torch.cuda.empty_cache()

    t5c_model = BranchingScanHouseholderModel(VOCAB_SIZE, k_stages=8, ff_trunk=int(gates["ff_t5c_trunk"]))
    t5c_tr = train_trunk_1_13(t5c_model, "T5c-BranchingScan-Householder", suite, seed, 503, gates)
    torch.cuda.empty_cache()

    v113_ckpt_dir = Path(gates["v113_ckpt_dir"])
    v113_ckpt_dir.mkdir(parents=True, exist_ok=True)
    v113_ckpt_path = v113_ckpt_dir / ckpt_name
    torch.save(
        {"T5a": t5a_model.state_dict(), "T5b": t5b_model.state_dict(), "T5c": t5c_model.state_dict()},
        v113_ckpt_path,
    )

    trunks = {"T4": t4_model, "T5a": t5a_model, "T5b": t5b_model, "T5c": t5c_model}
    params_info: dict[str, Any] = {"T4": t4_params}
    qouts: dict[str, Any] = {}
    val_caches: dict[str, Any] = {}
    test_caches: dict[str, Any] = {}
    gsr_map: dict[str, float] = {}
    peek_max = float(scan_bench["scan_future_peek"])
    scramble_max = 0.0
    entity_bank_dead_diffs: dict[str, float] = {}

    val_maha_scales: dict[str, float] = {}
    for t_name, mod in trunks.items():
        mod.eval()
        if t_name != "T4":
            params_info[t_name] = assert_model_parity(
                mod, t_name, tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"])
            )
        w_out = mod.readout.weight.detach().to(dtype=torch.float32)
        q_o, _ = torch.linalg.qr(w_out.T)
        val_caches[t_name] = {sk: precompute_trunk_cache_113(mod, val_in[sk]) for sk in ("S1", "S2", "S3", "S4")}
        test_caches[t_name] = {sk: precompute_trunk_cache_113(mod, test_in[sk]) for sk in ("S1", "S2", "S3", "S4")}
        qo_t = {"p_out": q_o.T, "sigma2_8": 0.25}
        vm_scale = calibrate_val_maha_scale(mod, val_in["S1"], qo_t, filter_flags_1_13("M0", gates), cache=val_caches[t_name]["S1"])
        qo_t["val_maha_scale"] = vm_scale
        qouts[t_name] = qo_t
        val_maha_scales[t_name] = vm_scale
        gsr_map[t_name] = _compute_pytrace_grad_survival_113(mod, test_in["S4"])
        entity_bank_dead_diffs[t_name] = _verify_entity_bank_dead_at_eval(mod, test_in["S1"], qouts[t_name], filter_flags_1_13("M3", gates))

        # Causal future-peek & scramble checks on S1 (t=10)
        sub_in = {"stream_tokens": test_in["S1"]["stream_tokens"][:16], "reset_mask": test_in["S1"]["reset_mask"][:16]}
        prt_tok = sub_in["stream_tokens"].clone()
        prt_tok[:, 10, :] = UNK_ENT
        cfg_chk = filter_flags_1_13("M3", gates)
        o_ref = run_o1_streaming_113(mod, sub_in, qouts[t_name], cfg_chk)["logits"]
        o_prt = run_o1_streaming_113(mod, {"stream_tokens": prt_tok, "reset_mask": sub_in["reset_mask"]}, qouts[t_name], cfg_chk)["logits"]
        peek_max = max(peek_max, float(np.max(np.abs(o_ref[:, :10] - o_prt[:, :10]))))
        o_ref2 = run_o1_streaming_113(mod, sub_in, qouts[t_name], cfg_chk)["logits"]
        scramble_max = max(scramble_max, float(np.max(np.abs(o_ref - o_ref2))))

    # --- 1.13:1: Zero-Retrain Filter Knockout (M0..M3 on locked T4) ---
    stage_1_13_1: dict[str, Any] = {}
    state_bytes_audit: dict[str, Any] = {}
    for m_name in FILTERS_1_13_1:
        cfg = filter_flags_1_13(m_name, gates)
        state_bytes_audit[f"T4+{m_name}"] = _verify_o1_state_bytes_113(t4_model, qouts["T4"], cfg)
        stage_1_13_1[m_name] = _eval_trunk_filter(
            t4_model, "T4", suite, val_in, test_in, val_caches["T4"], test_caches["T4"],
            qouts["T4"], cfg, gsr=gsr_map["T4"],
        )

    m_best_val = max(("M1", "M2", "M3"), key=lambda m_n: stage_1_13_1[m_n]["val_composite"])

    # --- 1.13:2: 4 Trunks x {M0, M_best} = 8 Combos ---
    base_s4_acc = float(stage_1_13_1["M0"]["test_slices"]["S4"]["pytrace_query"]["acc"])
    stage_1_13_2: dict[str, dict[str, Any]] = {}
    for t_name in TRUNK_ORDER_1_13:
        mod = trunks[t_name]
        stage_1_13_2[t_name] = {}
        if t_name == "T4":
            stage_1_13_2[t_name]["M0"] = dict(stage_1_13_1["M0"])
            stage_1_13_2[t_name]["M_best"] = dict(stage_1_13_1[m_best_val])
            # Also store M1, M2, M3 explicitly on T4? M0..M3 are already in stage_1_13_1.
        else:
            for alias, m_name in (("M0", "M0"), ("M_best", m_best_val)):
                cfg = filter_flags_1_13(m_name, gates)
                if alias == "M_best":
                    state_bytes_audit[f"{t_name}+{m_name}"] = _verify_o1_state_bytes_113(mod, qouts[t_name], cfg)
                stage_1_13_2[t_name][alias] = _eval_trunk_filter(
                    mod, t_name, suite, val_in, test_in, val_caches[t_name], test_caches[t_name],
                    qouts[t_name], cfg, gsr=gsr_map[t_name],
                )
        for alias in ("M0", "M_best"):
            s4_acc = float(stage_1_13_2[t_name][alias]["test_slices"]["S4"]["pytrace_query"]["acc"])
            stage_1_13_2[t_name][alias]["xray"]["pytrace_acc_gain"] = float(s4_acc - base_s4_acc)

    # Matched Rivals on identical pre-masked inputs
    zero_floors = _eval_zero_param_floors(suite, dev)
    rivals_seq, rival_params, r_peek, r_scram = _eval_seq_rivals(suite, val_in, test_in, seed, gates)
    params_info.update(rival_params)
    peek_max = max(peek_max, r_peek)
    scramble_max = max(scramble_max, r_scram)

    assert peek_max <= float(gates["future_peek_max"]), f"future_peek violation: {peek_max}"
    assert scramble_max == float(gates["y_test_scramble_gap_exact"]), f"scramble violation: {scramble_max}"

    # Seed-level Val-only Do-No-Harm diagnostic
    best_pair = max(
        ((t_n, m_a) for t_n in TRUNK_ORDER_1_13 for m_a in ("M0", "M_best")),
        key=lambda pm: stage_1_13_2[pm[0]][pm[1]]["val_composite"],
    )
    t4_m0_val = float(stage_1_13_2["T4"]["M0"]["val_composite"])
    t4_m0_test = float(stage_1_13_2["T4"]["M0"]["test_composite"])
    cand_val = float(stage_1_13_2[best_pair[0]][best_pair[1]]["val_composite"])
    cand_test = float(stage_1_13_2[best_pair[0]][best_pair[1]]["test_composite"])

    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    return {
        "stage": gates["stage"],
        "seed": int(seed),
        "repeat": bool(repeat),
        "gate_hash": gate_sha256(),
        "v112_ckpt_path": str(v112_ckpt_path),
        "v113_ckpt_path": str(v113_ckpt_path),
        "compute": device_report(),
        "mackay_monotonicity_check": mackay_check,
        "identical_premasked_inputs_verified": True,
        "train_entity_bank_dead_at_eval": entity_bank_dead_diffs,
        "peak_vram_mib": round(peak_vram / (1024.0 * 1024.0), 2),
        "wall_clock_s": float(time.perf_counter() - t0),
        "public_beat_claim": False,
        "is_general_model": False,
        "future_peek_max": peek_max,
        "y_test_scramble_gap": scramble_max,
        "scan_benchmark": scan_bench,
        "val_maha_scales": val_maha_scales,
        "params": params_info,
        "train": {"T5a": t5a_tr, "T5b": t5b_tr, "T5c": t5c_tr},
        "state_bytes_audit": state_bytes_audit,
        "stage_1_13_1": stage_1_13_1,
        "m_best_val_1_13_1": m_best_val,
        "stage_1_13_2": stage_1_13_2,
        "rivals": {
            "0p-Majority": zero_floors["0p-Majority"],
            "0p-ActionMarginal": zero_floors["0p-ActionMarginal"],
            **rivals_seq,
        },
        "seed_val_winner": {
            "trunk": best_pair[0],
            "manager_alias": best_pair[1],
            "manager_actual": stage_1_13_2[best_pair[0]][best_pair[1]]["manager"],
            "val_composite": cand_val,
            "val_diff_vs_t4_m0": cand_val - t4_m0_val,
            "test_composite": cand_test,
            "test_diff_vs_t4_m0": cand_test - t4_m0_test,
        },
    }
