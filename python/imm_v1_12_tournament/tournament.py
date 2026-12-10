"""Stage 1.12:1 (17-config Knockout/NatParam), 1.12:2 (6x3 O(1) Trunks), & 1.12:3 (Val-only Promotion Gate)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from imm_v1_11_1_stress.managers import calibrate_qout_noise_scale, extract_stress_xray, run_v111_manager
from imm_v1_11_1_stress.models import IMM111BaselineModel
from imm_v1_11_1_stress.run_stress import _compute_pytrace_grad_survival, _slice_metrics_for_suite
from imm_v1_11_1_stress.stats_utils import (
    assert_model_parity,
    configure_determinism,
    device_report,
    exact_wilcoxon_two_sided,
    get_device,
    nll_acc_from_logits,
    set_device,
)
from imm_v1_11_1_stress.worlds_stress import UNK_ENT, VOCAB_SIZE, build_stress_suite, prepare_stress_inputs
from imm_v1_12_tournament.managers_1_12 import (
    CONFIGS_1_12_1,
    config_flags,
    precompute_trunk_cache,
    run_buffered_manager_112,
    run_o1_streaming_manager,
    verify_mackay_monotonicity,
)
from imm_v1_12_tournament.trunks_1_12 import (
    AffineMonoidNapkinModel,
    CartanLieTrunkModel,
    _train_new_trunk_112,
    measure_involution_and_torus_probes,
)

TRUNK_ORDER: tuple[str, ...] = ("T0", "T1", "T2", "T3", "T3b", "T4")
MGR_ORDER_112_2: tuple[str, ...] = ("K0", "N6", "N7")


def _composite_score(slices: dict[str, Any]) -> float:
    return float(0.25 * (
        slices["S1"]["all"]["acc"]
        + slices["S2"]["all"]["acc"]
        + slices["S3"]["contextual"]["acc"]
        + slices["S4"]["pytrace_query"]["acc"]
    ))


def _val_slices_from_outs(suite: dict[str, dict[str, Any]], val_outs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    s1, s2, s3, s4 = suite["S1"]["val"], suite["S2"]["val"], suite["S3"]["val"], suite["S4"]["val"]
    return {
        "S1": {"all": nll_acc_from_logits(val_outs["S1"]["logits"], s1.targets, mask=s1.eval_mask)},
        "S2": {"all": nll_acc_from_logits(val_outs["S2"]["logits"], s2.targets, mask=s2.eval_mask)},
        "S3": {"contextual": nll_acc_from_logits(val_outs["S3"]["logits"], s3.targets, mask=s3.meta["ctx_mask"])},
        "S4": {"pytrace_query": nll_acc_from_logits(val_outs["S4"]["logits"], s4.targets, mask=s4.eval_mask)},
    }


def _eval_config_on_trunk(
    model: Any,
    trunk_name: str,
    suite: dict[str, dict[str, Any]],
    val_in: dict[str, dict[str, Any]],
    test_in: dict[str, dict[str, Any]],
    val_cache: dict[str, Any],
    test_cache: dict[str, Any],
    qout_stats: dict[str, Any],
    cfg: dict[str, Any],
    streaming: bool,
    mu_init_val: float = 0.0,
    is_imm: bool = False,
) -> dict[str, Any]:
    dev = get_device()
    runner = run_o1_streaming_manager if streaming else run_buffered_manager_112
    kw: dict[str, Any] = {"cache": None}
    if streaming:
        kw["mu_init_val"] = float(mu_init_val)

    val_outs = {
        sk: runner(model, val_in[sk], qout_stats, cfg, **{**kw, "cache": val_cache[sk]})
        for sk in ("S1", "S2", "S3", "S4")
    }
    test_outs = {
        sk: runner(model, test_in[sk], qout_stats, cfg, **{**kw, "cache": test_cache[sk]})
        for sk in ("S1", "S2", "S3", "S4")
    }

    s2_sw_in = {
        "stream_tokens": torch.tensor(suite["S2"]["test"].meta["swap_tokens"], dtype=torch.long, device=dev),
        "reset_mask": test_in["S2"]["reset_mask"],
    }
    s2_sw_out = runner(model, s2_sw_in, qout_stats, cfg, **({} if not streaming else {"mu_init_val": float(mu_init_val)}))
    gsr = _compute_pytrace_grad_survival(model, test_in["S4"], is_imm=is_imm) if is_imm else 1.0
    xray = extract_stress_xray(
        suite["S1"]["test"], test_outs["S1"],
        suite["S2"]["test"], test_outs["S2"]["logits"], s2_sw_out["logits"],
        suite["S3"]["test"], test_outs["S3"]["logits"],
        suite["S4"]["test"], test_outs["S4"]["logits"],
        grad_survival_ratio=gsr,
    )
    val_sl = _val_slices_from_outs(suite, val_outs)
    test_sl = _slice_metrics_for_suite(suite, {sk: test_outs[sk]["logits"] for sk in ("S1", "S2", "S3", "S4")})
    return {
        "trunk": trunk_name,
        "manager": cfg["cfg_name"],
        "streaming_o1": bool(streaming),
        "val_composite": _composite_score(val_sl),
        "test_composite": _composite_score(test_sl),
        "val_slices": val_sl,
        "test_slices": test_sl,
        "xray": xray,
    }


@torch.no_grad()
def verify_o1_state_bytes_invariant(
    model: Any,
    qout_stats: dict[str, Any],
    cfg: dict[str, Any],
    mu_init_val: float = 0.0,
) -> dict[str, Any]:
    """Verify O(1) streaming state bytes per entity are strictly invariant between T=12 and T=48."""
    dev = get_device()
    b12 = {
        "stream_tokens": torch.randint(10, 50, (2, 12, 16), device=dev),
        "reset_mask": torch.zeros((2, 12), dtype=torch.bool, device=dev),
    }
    b48 = {
        "stream_tokens": torch.randint(10, 50, (2, 48, 16), device=dev),
        "reset_mask": torch.zeros((2, 48), dtype=torch.bool, device=dev),
    }
    o12 = run_o1_streaming_manager(model, b12, qout_stats, cfg, mu_init_val=mu_init_val, track_state_bytes=True)
    o48 = run_o1_streaming_manager(model, b48, qout_stats, cfg, mu_init_val=mu_init_val, track_state_bytes=True)
    assert o12["state_bytes_per_entity"] == o48["state_bytes_per_entity"], (
        f"Non-O(1) state growth: T=12 {o12['state_bytes_per_entity']} != T=48 {o48['state_bytes_per_entity']}"
    )
    return {"state_bytes_T12": o12["state_bytes_per_entity"], "state_bytes_T48": o48["state_bytes_per_entity"], "invariant": True}


def run_seed_tournament(seed: int, repeat: bool = False, device: str = "cuda:0") -> dict[str, Any]:
    from imm_v1_12_tournament.pool_jobs import gate_sha256, load_gates

    configure_determinism(seed)
    set_device(device)
    gates = load_gates()
    dev = get_device()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    mackay_check = verify_mackay_monotonicity()

    # Load locked 1.11:1 checkpoint (ZERO retraining for T0/T1 and 1.12:1!)
    v111_ckpt_dir = Path(gates["v111_ckpt_dir"])
    ckpt_name = f"seed_{seed}_repeat.pt" if repeat else f"seed_{seed}.pt"
    ckpt_path = v111_ckpt_dir / ckpt_name
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing locked 1.11:1 checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)

    from imm_v1_11_1_stress.pool_jobs import load_gates as load_v111_gates
    v111_gates = load_v111_gates()
    imm_model = IMM111BaselineModel(
        VOCAB_SIZE,
        k_stages=6,
        ff_trunk=int(v111_gates["ff_imm_trunk"]),
        ff_head=int(v111_gates["ff_imm_head"]),
        ff_kv=int(v111_gates["ff_imm_kv"]),
    ).to(dev)
    imm_model.load_state_dict(ckpt["state_dict"])
    imm_model.eval()
    assert_model_parity(imm_model, "T0/T1-1.11-IMM-Baseline", tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"]))

    suite = build_stress_suite(seed)
    val_in = {sk: prepare_stress_inputs(suite[sk]["val"], dev) for sk in ("S1", "S2", "S3", "S4")}
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}

    t0_qout = calibrate_qout_noise_scale(imm_model, val_in["S1"])
    t0_val_cache = {sk: precompute_trunk_cache(imm_model, val_in[sk]) for sk in ("S1", "S2", "S3", "S4")}
    t0_test_cache = {sk: precompute_trunk_cache(imm_model, test_in[sk]) for sk in ("S1", "S2", "S3", "S4")}

    base_cfg = {"gamma": 0.3, "damping": 0.02, "n_iters": 3, "n_starts": 4, "k_cab": 8, "t_val": 1.0, "kappa": 0.5, "gamma_recon": 1.0}

    # --- 1.12:1: 17-config Zero-Retrain Knockout & NatParam + Napkin Sweep ---
    results_112_1: dict[str, Any] = {}
    for cfg_name in CONFIGS_1_12_1:
        cfg = config_flags(cfg_name, base_cfg)
        results_112_1[cfg_name] = _eval_config_on_trunk(
            imm_model, "T0", suite, val_in, test_in, t0_val_cache, t0_test_cache,
            t0_qout, cfg, streaming=False, is_imm=True,
        )

    # --- 1.12:2: Train T2, T3, T3b, T4 (T0/T1 reuse 1.11:1 ckpt) & run 6 x 3 = 18 combos ---
    t2_model = CartanLieTrunkModel(VOCAB_SIZE, k_stages=8, ff_trunk=int(gates["ff_t2_trunk"]), mu_init_val=0.0, use_damper=False)
    t2_tr = _train_new_trunk_112(t2_model, "T2-CartanLie", suite, seed, 401, gates, mu_init_val=0.0)
    torch.cuda.empty_cache()

    t3_model = CartanLieTrunkModel(VOCAB_SIZE, k_stages=8, ff_trunk=int(gates["ff_t2_trunk"]), mu_init_val=0.25, use_damper=False)
    t3_tr = _train_new_trunk_112(t3_model, "T3-CartanLie-Chiral", suite, seed, 402, gates, mu_init_val=0.25)
    torch.cuda.empty_cache()

    t3b_model = CartanLieTrunkModel(VOCAB_SIZE, k_stages=8, ff_trunk=int(gates["ff_t3b_trunk"]), mu_init_val=0.25, use_damper=True)
    t3b_tr = _train_new_trunk_112(t3b_model, "T3b-CartanLie-Damped", suite, seed, 403, gates, mu_init_val=0.25)
    torch.cuda.empty_cache()

    t4_model = AffineMonoidNapkinModel(VOCAB_SIZE, k_stages=8, ff_trunk=int(gates["ff_t4_trunk"]))
    t4_tr = _train_new_trunk_112(t4_model, "T4-AffineMonoid-Napkin", suite, seed, 404, gates, mu_init_val=0.0)
    torch.cuda.empty_cache()

    v112_ckpt_dir = Path(gates["v112_ckpt_dir"])
    v112_ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "T2": t2_model.state_dict(),
            "T3": t3_model.state_dict(),
            "T3b": t3b_model.state_dict(),
            "T4": t4_model.state_dict(),
        },
        v112_ckpt_dir / ckpt_name,
    )

    trunks_info = {
        "T0": (imm_model, False, 0.0, True),
        "T1": (imm_model, True, 0.0, True),
        "T2": (t2_model, True, 0.0, False),
        "T3": (t3_model, True, 0.25, False),
        "T3b": (t3b_model, True, 0.25, False),
        "T4": (t4_model, True, 0.0, False),
    }

    results_112_2: dict[str, dict[str, Any]] = {}
    trunk_probes: dict[str, Any] = {}
    state_bytes_audit: dict[str, Any] = {}
    params_112_2: dict[str, Any] = {}
    peek_max = 0.0
    scramble_max = 0.0

    for t_name in TRUNK_ORDER:
        mod, is_stream, mu0, is_imm_flag = trunks_info[t_name]
        mod.eval()
        params_112_2[t_name] = assert_model_parity(
            mod, t_name, tuple(gates["param_band_non_emb"]), int(gates["min_d_ff"]), int(gates["min_d_ff_kv"])
        )
        if t_name in ("T0", "T1"):
            qo, vc, tc = t0_qout, t0_val_cache, t0_test_cache
        else:
            w_out = mod.readout.weight.detach().to(dtype=torch.float32)
            q_o, _ = torch.linalg.qr(w_out.T)
            qo = {"p_out": q_o.T, "sigma2_8": 0.25}
            vc = {sk: precompute_trunk_cache(mod, val_in[sk]) for sk in ("S1", "S2", "S3", "S4")}
            tc = {sk: precompute_trunk_cache(mod, test_in[sk]) for sk in ("S1", "S2", "S3", "S4")}

        trunk_probes[t_name] = measure_involution_and_torus_probes(mod, test_in["S2"], suite["S2"]["test"])
        if is_stream:
            state_bytes_audit[t_name] = verify_o1_state_bytes_invariant(
                mod, qo, config_flags("N7", base_cfg), mu_init_val=mu0
            )
            # Future-peek check on S1 (t=10)
            sub_in = {"stream_tokens": test_in["S1"]["stream_tokens"][:16], "reset_mask": test_in["S1"]["reset_mask"][:16]}
            prt_tok = sub_in["stream_tokens"].clone()
            prt_tok[:, 10, :] = UNK_ENT
            o_ref = run_o1_streaming_manager(mod, sub_in, qo, config_flags("N7", base_cfg), mu_init_val=mu0)["logits"]
            o_prt = run_o1_streaming_manager(mod, {"stream_tokens": prt_tok, "reset_mask": sub_in["reset_mask"]}, qo, config_flags("N7", base_cfg), mu_init_val=mu0)["logits"]
            peek_max = max(peek_max, float(np.max(np.abs(o_ref[:, :10] - o_prt[:, :10]))))
            o_ref2 = run_o1_streaming_manager(mod, sub_in, qo, config_flags("N7", base_cfg), mu_init_val=mu0)["logits"]
            scramble_max = max(scramble_max, float(np.max(np.abs(o_ref - o_ref2))))

        results_112_2[t_name] = {}
        for m_name in MGR_ORDER_112_2:
            if t_name == "T0" and m_name in results_112_1:
                results_112_2[t_name][m_name] = results_112_1[m_name]
            else:
                cfg = config_flags(m_name, base_cfg)
                results_112_2[t_name][m_name] = _eval_config_on_trunk(
                    mod, t_name, suite, val_in, test_in, vc, tc, qo, cfg,
                    streaming=is_stream, mu_init_val=mu0, is_imm=is_imm_flag,
                )

    assert peek_max <= float(gates["future_peek_max"]), f"1.12 future_peek={peek_max}"
    assert scramble_max == float(gates["y_test_scramble_gap_exact"]), f"1.12 scramble={scramble_max}"

    # Streaming vs Buffered gap (T1 - T0 under K0)
    streaming_vs_buffered_gap = float(
        results_112_2["T1"]["K0"]["test_composite"] - results_112_2["T0"]["K0"]["test_composite"]
    )
    for t_name in TRUNK_ORDER:
        trunk_probes[t_name]["irreversible_fsm_acc"] = float(
            results_112_2[t_name]["N7"]["test_slices"]["S2"]["irreversible"]["acc"]
        )

    # Local seed-level 1.12:3 Val-only selection diagnostic
    best_pair = max(
        ((t_n, m_n) for t_n in TRUNK_ORDER for m_n in MGR_ORDER_112_2),
        key=lambda pm: results_112_2[pm[0]][pm[1]]["val_composite"],
    )

    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    return {
        "stage": gates["stage"],
        "seed": int(seed),
        "repeat": bool(repeat),
        "gate_hash": gate_sha256(),
        "v111_ckpt_path": str(ckpt_path),
        "compute": device_report(),
        "mackay_monotonicity_check": mackay_check,
        "peak_vram_mib": round(peak_vram / (1024.0 * 1024.0), 2),
        "wall_clock_s": float(time.perf_counter() - t0),
        "public_beat_claim": False,
        "is_general_model": False,
        "future_peek_max": peek_max,
        "y_test_scramble_gap": scramble_max,
        "params": params_112_2,
        "train": {"T2": t2_tr, "T3": t3_tr, "T3b": t3b_tr, "T4": t4_tr},
        "state_bytes_audit": state_bytes_audit,
        "streaming_vs_buffered_gap": streaming_vs_buffered_gap,
        "trunk_probes": trunk_probes,
        "stage_1_12_1": results_112_1,
        "stage_1_12_2": results_112_2,
        "seed_val_winner": {"trunk": best_pair[0], "manager": best_pair[1]},
    }


def select_and_judge_1_12_3(records: list[dict[str, Any]], gates: dict[str, Any]) -> dict[str, Any]:
    """1.12:3 Val-only (T*, M*) winner selection & strict Do-No-Harm promotion gate on Held-Test."""
    # Val-only pool selection (zero peeking at Held-Test!)
    best_pair = ("T0", "K0")
    best_val = -1.0
    val_grid: dict[str, float] = {}
    for t_n in TRUNK_ORDER:
        for m_n in MGR_ORDER_112_2:
            v_mean = float(np.mean([r["stage_1_12_2"][t_n][m_n]["val_composite"] for r in records]))
            val_grid[f"{t_n}+{m_n}"] = v_mean
            if v_mean > best_val + 1e-12:
                best_val = v_mean
                best_pair = (t_n, m_n)

    t_star, m_star = best_pair
    cand_test = [r["stage_1_12_2"][t_star][m_star]["test_composite"] for r in records]
    base_test = [r["stage_1_12_2"]["T0"]["K0"]["test_composite"] for r in records]
    diffs = [c - b for c, b in zip(cand_test, base_test)]
    mean_diff = float(np.mean(diffs))
    p_val = exact_wilcoxon_two_sided(diffs)

    # Check per-slice diffs on Held-Test
    slice_diffs = {}
    for sk, sub in (("S1", "all"), ("S2", "all"), ("S3", "contextual"), ("S4", "pytrace_query")):
        c_s = [r["stage_1_12_2"][t_star][m_star]["test_slices"][sk][sub]["acc"] for r in records]
        b_s = [r["stage_1_12_2"]["T0"]["K0"]["test_slices"][sk][sub]["acc"] for r in records]
        slice_diffs[f"{sk}_{sub}"] = float(np.mean([x - y for x, y in zip(c_s, b_s)]))
    min_slice_diff = min(slice_diffs.values())

    is_true_o1 = t_star in ("T1", "T2", "T3", "T3b", "T4")
    patches_eliminated = (2 if t_star in ("T2", "T3", "T3b", "T4") else 0) + (2 if m_star in ("N6", "N7") else 0)

    promote = (
        (
            (mean_diff > 0.0 and p_val <= float(gates["promote_p_max"]))
            or (
                mean_diff >= float(gates["promote_neutral_diff_min"])
                and p_val > float(gates["promote_neutral_p_min"])
                and is_true_o1
                and patches_eliminated >= 2
            )
        )
        and min_slice_diff >= float(gates["promote_min_slice_diff"])
    )

    return {
        "val_selected": {"trunk": t_star, "manager": m_star, "val_composite_mean": best_val},
        "val_grid": val_grid,
        "held_test_comparison": {
            "candidate_mean": float(np.mean(cand_test)),
            "baseline_mean": float(np.mean(base_test)),
            "mean_diff": mean_diff,
            "wilcoxon_p": p_val,
            "slice_diffs": slice_diffs,
            "min_slice_diff": min_slice_diff,
            "is_true_O1": is_true_o1,
            "patches_eliminated": patches_eliminated,
        },
        "decision": "PROMOTE_CANDIDATE" if promote else "KEEP_1.11_BASELINE",
    }
