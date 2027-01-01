"""CPU unit & integration tests for IMM v1.41 Unified H_150M Trunk & Scoreboard Synthesizer."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
from typing import Any

import torch

from imm_v1_40_zero_crutch.models_1_40 import V140_TIERS, build_v140_model
from imm_v1_41_inhouse import O1_STATE_BYTES_MAX_H150M
from imm_v1_41_inhouse.ast_zero_crutch_v141 import (
    compute_v141_o1_state_bytes,
    scan_directory,
    scan_python_file,
)
from imm_v1_41_inhouse.track_b2_eext_ring import BoundedEExtRing
from imm_v1_41_inhouse.trunk_v141_h150m import (
    SIGNED_BY_MODEL,
    assemble_v141_h150m_trunk,
    build_and_write_v141_scoreboard,
    main as trunk_main,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
INHOUSE_PKG_DIR = REPO_ROOT / "python" / "imm_v1_41_inhouse"
LIVE_RUN_DIR = Path("/data/imm_v1_41_inhouse_run")
LIVE_S2_DIR = LIVE_RUN_DIR / "stage2_h150m"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _synthetic_home_path(tail: str) -> str:
    return "/".join(["", "home", "alice", "secret_workspace", tail])


def _make_full_synthetic_receipts(
    r_dir: Path,
    s2_dir: Path,
    *,
    a1_pass: bool = True,
    a2_pass: bool = True,
    a3_k2_pass: bool = True,
    b2_s2_pass: bool = True,
    inject_home_leak: bool = True,
) -> None:
    leak = _synthetic_home_path("ckpts/model.pt") if inject_home_leak else "/data/ckpts/model.pt"

    a1_payload = {
        "tier": "XL_10M",
        "timestamp_utc": "2026-12-28T00:10:00Z",
        "init_ckpt_meta": {"ckpt_path": leak},
        "arms": {
            "a1_full": {
                "val_mixed_ppl_deg_pct": 0.42,
                "task_a_retained_validity": 100.0,
                "p3_overwrite_acc_pct": 100.0,
            },
            "permuted_falsification": {
                "val_mixed_ppl_deg_pct": 7.50 if a1_pass else 1.52,
            },
        },
        "gate_g_a1_criteria": {
            "forgetting_reduction_ratio": 62.33,
            "permuted_falsification_degrades_ge_5pct": a1_pass,
        },
        "gate_g_a1_passed": a1_pass,
        "signed_by_model": SIGNED_BY_MODEL,
    }
    _write_json(r_dir / "gate_g_a1_receipt.json", a1_payload)
    if a1_pass:
        _write_json(s2_dir / "gate_g_a1_receipt.json", {**a1_payload, "tier": "H_150M"})

    arch_m_bpl = [0] * 5 + [32] * 10 + [0] * 5
    a2_payload = {
        "tier": "H_150M",
        "timestamp_utc": "2026-12-28T00:11:00Z",
        "winner": "Arch-M",
        "architectures": {"Arch-M": {"booths_per_layer": arch_m_bpl}},
        "comparisons_vs_arch_u": {
            "tok_per_s_gain_pct": 18.4 if a2_pass else 2.1,
            "val_bpb_delta_pct": -3.1 if a2_pass else 0.4,
            "p3_16_entity_gain_pp": 6.5 if a2_pass else 1.0,
            "blimp_delta_pp": 0.1,
            "piqa_delta_pp": 0.0,
        },
        "gate_g_a2_criteria": {"o1_state_bytes_exact_match": True},
        "gate_g_a2_passed": a2_pass,
        "signed_by_model": SIGNED_BY_MODEL,
    }
    _write_json(r_dir / "gate_g_a2_receipt.json", {**a2_payload, "tier": "XL_10M"})
    _write_json(s2_dir / "gate_g_a2_receipt.json", a2_payload)

    _write_json(
        r_dir / "gate_g_a3_receipt.json",
        {
            "timestamp_utc": "2026-12-28T00:12:00Z",
            "parity_and_stress": {
                "max_abs_err": 1.53e-5,
                "parity_passed": True,
                "nan_faults": 0,
                "non_pd_faults": 0,
                "stress_passed": True,
            },
            "bench_h150m": {
                "baseline_h150m_tok_s": 11069.07,
                "h150m_tok_per_s": 13900.0 if a3_k2_pass else 10255.57,
                "h150m_speedup_x": 1.256 if a3_k2_pass else 0.927,
                "bench_passed": a3_k2_pass,
            },
            "wsd_proxy": {
                "epochs_consumed": 5.9e-5,
                "monotonic_val_bpb": True,
                "wsd_passed": True,
            },
            "gate_g_a3_passed": a3_k2_pass,
            "signed_by_model": SIGNED_BY_MODEL,
        },
    )

    b1_payload = {
        "tier": "H_150M",
        "timestamp_utc": "2026-12-28T00:13:00Z",
        "init_ckpt": {"ckpt_path": leak},
        "v1_emission": {"top1_rate": 0.80, "top5_rate": 0.92},
        "v3_ungated": {"fp_rate_pct": 0.0, "max_ppl_drift_pct": 0.05},
        "live_distractor_chat": {"passed_runs": 10, "total_runs": 10},
        "passed": True,
        "signed_by_model": SIGNED_BY_MODEL,
    }
    _write_json(r_dir / "gate_g_b1_receipt.json", {**b1_payload, "tier": "XL_10M"})
    _write_json(s2_dir / "gate_g_b1_receipt.json", b1_payload)

    b2_base = {
        "tier": "XL_10M",
        "timestamp_utc": "2026-12-28T00:14:00Z",
        "crowding_soak": {
            "recurring_survival_pct": 100.0,
            "one_off_uuid_residency_pct": 0.1,
            "telemetry": {
                "active_slots": 256,
                "max_slots": 256,
                "ring_bytes": 404228,
                "ring_mib": 0.385502,
                "evictions_total": 1347,
            },
        },
        "horizon_multiplier": {
            "generation_step_reduction_pct": 25.359,
            "effective_horizon_gain_pct": 441.667,
        },
        "passed": True,
        "signed_by_model": SIGNED_BY_MODEL,
    }
    _write_json(r_dir / "gate_g_b2_receipt.json", b2_base)
    _write_json(
        s2_dir / "gate_g_b2_receipt.json",
        {
            **b2_base,
            "tier": "H_150M",
            "crowding_soak": {
                **b2_base["crowding_soak"],
                "recurring_survival_pct": 100.0 if b2_s2_pass else 42.0,
            },
            "passed": b2_s2_pass,
        },
    )

    c1_payload = {
        "tier": "H_150M",
        "timestamp_utc": "2026-12-28T00:15:00Z",
        "multi_needle_overwrite_sweep": {
            "32000": {"v3_recall_pct": 91.0, "stale_intrusion_pct": 1.2, "cholesky_faults": 0, "nan_faults": 0},
            "64000": {"v3_recall_pct": 84.0, "stale_intrusion_pct": 2.0, "cholesky_faults": 0, "nan_faults": 0},
        },
        "ablation_uniform_decay_control": {"64000": {"v3_recall_pct": 31.0}},
        "order_invariance_audit": {"mean_pairwise_jsd_nats": 0.012, "offdiag_router_cos": 0.04},
        "gate_passed": True,
        "signed_by_model": SIGNED_BY_MODEL,
    }
    _write_json(r_dir / "gate_g_c1_receipt.json", {**c1_payload, "tier": "XL_10M"})
    _write_json(s2_dir / "gate_g_c1_receipt.json", c1_payload)

    d1_payload = {
        "tier": "H_150M",
        "timestamp_utc": "2026-12-28T00:16:00Z",
        "ckpt": leak,
        "criteria": {
            "min_retention_ratio": 1.0,
            "speedup_2doc_x": 1.88,
            "speedup_4doc_x": 3.53,
            "pd_cholesky_validity_rate": 1.0,
            "min_pp_gain_vs_naive": 100.0,
        },
        "passed": True,
        "signed_by_model": SIGNED_BY_MODEL,
    }
    _write_json(r_dir / "gate_g_d1_receipt.json", {**d1_payload, "tier": "XL_10M"})
    _write_json(s2_dir / "gate_g_d1_receipt.json", d1_payload)

    d2_payload = {
        "tier": "H_150M",
        "timestamp_utc": "2026-12-28T00:17:00Z",
        "criteria": {
            "h150m_b16_allocated_mib": 38.82,
            "clone_plus_commit_median_ms": 0.40,
            "discard_parent_max_abs_diff": 0.0,
            "pass_rate_lift": 0.4375,
            "mean_ticks_per_token": 1.14,
        },
        "passed": True,
        "signed_by_model": SIGNED_BY_MODEL,
    }
    _write_json(r_dir / "gate_g_d2_receipt.json", {**d2_payload, "tier": "XL_10M"})
    _write_json(s2_dir / "gate_g_d2_receipt.json", d2_payload)

    d3_payload = {
        "tier": "H_150M",
        "timestamp_utc": "2026-12-28T00:18:00Z",
        "epistemic_calibration": {
            "stored_vs_unseen_auroc": 1.0,
            "hallucination_reduction": 1.0,
            "mean_tr_sigma": 0.41,
            "max_tr_sigma": 1.28,
            "mean_d_m_sq": 2.15,
            "p95_d_m_sq": 6.40,
        },
        "sleep_consolidation": {
            "final_fact_retention": 1.0,
            "interference_reduction": 0.99966,
        },
        "packet_and_quant_handoff": {
            "h150m_raw_mib": 0.945,
            "h150m_packed_mib": 0.775,
            "h150m_crc32": 172783760,
            "crc32_bitflip_rejection_rate": 1.0,
            "ppl_drift_int8": 0.0286,
            "ppl_drift_int4": 0.0163,
            "ten_turn_slot_continuity": 1.0,
        },
        "criteria": {
            "epistemic_auroc": 1.0,
            "hallucination_reduction": 1.0,
            "sleep_5cycle_fact_retention": 1.0,
            "sleep_interference_reduction": 0.99966,
            "h150m_raw_mib": 0.945,
            "h150m_packed_mib": 0.775,
            "crc32_rejection_rate": 1.0,
            "ppl_drift_int8": 0.0286,
            "ppl_drift_int4": 0.0163,
            "ten_turn_slot_continuity": 1.0,
        },
        "passed": True,
        "signed_by_model": SIGNED_BY_MODEL,
    }
    _write_json(r_dir / "gate_g_d3_receipt.json", {**d3_payload, "tier": "XL_10M"})
    _write_json(s2_dir / "gate_g_d3_receipt.json", d3_payload)

    pkt_payload = {
        "schema": "imm_v1_41_packet_health_v1",
        "tier": "H_150M",
        "h150m_raw_mib": 0.945,
        "h150m_packed_mib": 0.775,
        "crc32_verified": True,
        "ppl_drift_int8": 0.0286,
        "ppl_drift_int4": 0.0163,
        "ten_turn_slot_continuity": 1.0,
        "healthy": True,
        "note_path": leak,
        "signed_by_model": SIGNED_BY_MODEL,
    }
    _write_json(r_dir / "packet_health_telemetry.json", {**pkt_payload, "tier": "XL_10M"})
    _write_json(s2_dir / "packet_health_telemetry.json", pkt_payload)


def test_ast_zero_crutch_zero_violations() -> None:
    """Verify zero AST zero-crutch violations across v1.41 package and this test file."""
    pkg_report = scan_directory(INHOUSE_PKG_DIR)
    assert pkg_report["passed"] is True, f"AST violations: {pkg_report['violations']}"
    assert pkg_report["violations_count"] == 0
    assert scan_python_file(Path(__file__)) == []


def test_h150m_o1_state_bytes_within_budget() -> None:
    """Verify exact H_150M O(1) state bytes <= 2.80 MiB (2,936,012 B) vs live model tensor nbytes."""
    h_cfg = V140_TIERS["H_150M"]
    n_l0 = int(h_cfg["n_layers"]) - len(h_cfg["l1_indices"])
    assert n_l0 == 12
    canonical_bpl = [0] * n_l0 + [int(h_cfg["n_booths"])] * len(h_cfg["l1_indices"])
    canon = compute_v141_o1_state_bytes(
        n_layers=int(h_cfg["n_layers"]),
        h_rot=int(h_cfg["H_rot"]),
        h_delta=int(h_cfg["H_delta"]),
        d_head=int(h_cfg["d_head"]),
        booths_per_layer=canonical_bpl,
        h_l1=int(h_cfg["H_L1"]),
        d_model=int(h_cfg["d_model"]),
        e_ext_slots=256,
        e_ext_dtype_bytes=2,
        n_l0_layers=n_l0,
    )
    assert canon["e_ext_ring_bytes"] == 404_244
    assert canon["total_o1_state_bytes"] <= O1_STATE_BYTES_MAX_H150M
    assert round(canon["total_o1_state_bytes"] / (1024.0 * 1024.0), 3) == 2.788

    # Compare directly against an instantiated H_150M model + BoundedEExtRing on CPU
    model = build_v140_model("H_150M", device="cpu")
    prefix = torch.randint(12, 1000, (1, 8), dtype=torch.long)
    model_state_nbytes = sum(t.numel() * t.element_size() for t in model.o1_state_tensors(prefix))
    ring = BoundedEExtRing(max_slots=256, d_model=int(h_cfg["d_model"]), device="cpu")
    ring_nbytes = ring.ring_bytes() + 16  # +2 int64 scalar counters (step_count, evictions_total)
    booth_readout_reserved = int(h_cfg["H_L1"]) * 2 * 8 * 4  # [z_bind, z_birth] FP32
    assert model_state_nbytes + ring_nbytes + booth_readout_reserved == canon["total_o1_state_bytes"]

    arch_m_bpl = [0] * 5 + [32] * 10 + [0] * 5
    arch_m = compute_v141_o1_state_bytes(
        n_layers=20,
        h_rot=6,
        h_delta=6,
        d_head=64,
        booths_per_layer=arch_m_bpl,
        h_l1=6,
        d_model=768,
        e_ext_slots=256,
        e_ext_dtype_bytes=2,
        n_l0_layers=10,
    )
    assert arch_m["total_o1_state_bytes"] <= O1_STATE_BYTES_MAX_H150M


def test_selective_promotion_quarantine_and_zero_home_leaks(tmp_path: Path) -> None:
    """Verify Two-Stage Promotion Rule, honest G-A3 quarantine, Stage-2 veto, and path sanitization."""
    r_dir = tmp_path / "run_case1"
    s2_dir = r_dir / "stage2_h150m"
    pub_dir = tmp_path / "public_case1"

    # Case 1: G-A1 fails falsification, G-A3 WSD proxy passes while K2 fails (0.93x), G-B2 passes S1 but fails S2
    _make_full_synthetic_receipts(
        r_dir,
        s2_dir,
        a1_pass=False,
        a2_pass=True,
        a3_k2_pass=False,
        b2_s2_pass=False,
        inject_home_leak=True,
    )

    # Synthetic base_ckpt on CPU with a v1.39 crutch key to verify audit
    ckpt_path = tmp_path / "h150m_base.pt"
    torch.save(
        {
            "model_state_dict": {
                "tok_emb.weight": torch.zeros(4, 4),
                "stationary_mean_l0": torch.zeros(4),
            }
        },
        ckpt_path,
    )

    trunk = assemble_v141_h150m_trunk(r_dir, s2_dir, base_ckpt=ckpt_path, device="cpu")
    assert trunk["signed_by_model"] == SIGNED_BY_MODEL
    assert trunk["o1_state_bytes"]["within_budget"] is True
    assert trunk["o1_state_bytes"]["current_bytes"] <= O1_STATE_BYTES_MAX_H150M
    assert trunk["base_ckpt_info"]["stripped_crutch_keys"] == ["stationary_mean_l0"]

    promoted_mods = {m["module"] for m in trunk["promoted_modules"]}
    quarantined_by_mod = {m["module"]: m for m in trunk["quarantined_modules"]}

    # Honest G-A3 quarantine: SinglePassWSDStreamer is NOT promoted when G-A3 fails
    assert "SinglePassWSDStreamer + wsd_lr_multiplier" not in promoted_mods
    assert "block_associative_spd8_k2" in quarantined_by_mod
    assert quarantined_by_mod["block_associative_spd8_k2"]["fallback_module"] == "v1_40_384cta_fused_sqrt_spd8_cholesky_l1"
    assert "unit-verified infrastructure" in quarantined_by_mod["block_associative_spd8_k2"]["reason"]
    assert trunk["trunk_config"]["k2_kernel"] == "v1_40_384cta_fused_sqrt_spd8_cholesky_l1"

    # Stage-1 A1 fail and Stage-2 B2 fail both quarantined
    assert "ActivationNullSpaceProjector + FisherCurvatureAnchor" in quarantined_by_mod
    assert "BoundedEExtRing (M=256, BF16)" in quarantined_by_mod

    sb = build_and_write_v141_scoreboard(r_dir, s2_dir, pub_dir)
    assert sb["signed_by_model"] == SIGNED_BY_MODEL
    assert sb["status"] == "FAIL"
    assert len(sb["gates"]) == 9

    for out_file in [
        r_dir / "v1_41_gate_scoreboard.json",
        pub_dir / "v1_41_gate_scoreboard.json",
        pub_dir / "gate_g_a1_receipt.json",
        pub_dir / "stage2_h150m" / "gate_g_d1_receipt.json",
        pub_dir / "packet_health_telemetry.json",
        pub_dir / "stage2_h150m" / "packet_health_telemetry.json",
    ]:
        assert out_file.is_file()
        raw_txt = out_file.read_text(encoding="utf-8")
        assert "/home/" not in raw_txt


def test_zero_float_preservation_and_c1_spd8_fallback(tmp_path: Path) -> None:
    """Verify exact 0.0 metrics are never dropped by falsy checks and G-C1 mean_tr_sigma/mean_d_m2 flow through."""
    r_dir = tmp_path / "run_zero"
    s2_dir = r_dir / "stage2_h150m"
    pub_dir = tmp_path / "public_zero"

    _write_json(
        r_dir / "gate_g_c1_receipt.json",
        {
            "tier": "XL_10M",
            "train_stats": {
                "telemetry": {
                    "mean_tr_sigma": 0.0,
                    "mean_d_m2": 0.0,
                }
            },
            "multi_needle_overwrite_sweep": {
                "32000": {"v3_recall_pct": 0.0, "stale_intrusion_pct": 0.0, "cholesky_faults": 0, "nan_faults": 0},
                "64000": {"v3_recall_pct": 0.0, "stale_intrusion_pct": 0.0, "cholesky_faults": 0, "nan_faults": 0},
            },
            "gate_passed": False,
            "signed_by_model": SIGNED_BY_MODEL,
        },
    )
    _write_json(
        s2_dir / "gate_g_d3_receipt.json",
        {
            "tier": "H_150M",
            "epistemic_calibration": {"stored_vs_unseen_auroc": 1.0, "hallucination_reduction": 1.0},
            "sleep_consolidation": {"final_fact_retention": 1.0, "interference_reduction": 0.99},
            "packet_and_quant_handoff": {
                "h150m_raw_mib": 0.95,
                "h150m_packed_mib": 0.77,
                "h150m_crc32": 123456,
                "crc32_bitflip_rejection_rate": 1.0,
                "ppl_drift_int8": 0.0,
                "ppl_drift_int4": 0.0,
                "ten_turn_slot_continuity": 1.0,
            },
            "passed": True,
            "signed_by_model": SIGNED_BY_MODEL,
        },
    )
    sb = build_and_write_v141_scoreboard(r_dir, s2_dir, pub_dir)
    assert sb["spd8_epistemic_telemetry"]["mean_tr_sigma"] == 0.0
    assert sb["spd8_epistemic_telemetry"]["mean_d_m_sq"] == 0.0
    assert sb["spd8_epistemic_telemetry"]["recall_32k_pct"] == 0.0
    assert sb["imm_state_packet_telemetry"]["int8_ppl_drift_pct"] == 0.0
    assert sb["imm_state_packet_telemetry"]["int4_ppl_drift_pct"] == 0.0


def test_all_pass_promotion_and_cli(tmp_path: Path) -> None:
    """Verify full 9/9 PASS promotion and CLI entrypoint."""
    r_dir = tmp_path / "run_pass"
    s2_dir = r_dir / "stage2_h150m"
    pub_dir = tmp_path / "public_pass"

    _make_full_synthetic_receipts(
        r_dir,
        s2_dir,
        a1_pass=True,
        a2_pass=True,
        a3_k2_pass=True,
        b2_s2_pass=True,
        inject_home_leak=False,
    )

    rc = trunk_main(
        [
            "--receipts-dir",
            str(r_dir),
            "--s2-dir",
            str(s2_dir),
            "--public-out-dir",
            str(pub_dir),
        ]
    )
    assert rc == 0

    sb = json.loads((pub_dir / "v1_41_gate_scoreboard.json").read_text(encoding="utf-8"))
    assert sb["status"] == "PASS"
    assert sb["quarantined_modules"] == []
    assert sb["pending_stage2_modules"] == []
    assert len(sb["promoted_modules"]) == 10  # 8 gates + 2 G-A3 components (WSD + K2)
    assert sb["trunk_config"]["k2_kernel"] == "v1_41_block_associative_spd8_k2"
    assert sb["o1_state_bytes"]["within_budget"] is True
    assert sb["e_ext_ring_telemetry"]["active_slots"] == 256
    assert math.isclose(sb["spd8_epistemic_telemetry"]["mean_tr_sigma"], 0.41, rel_tol=1e-6)
    assert math.isclose(sb["spd8_epistemic_telemetry"]["mean_d_m_sq"], 2.15, rel_tol=1e-6)
    assert sb["imm_state_packet_telemetry"]["crc32_ok"] is True
    assert sb["imm_state_packet_telemetry"]["crc32_hex"] == f"0x{172783760:08x}"


def test_compatibility_with_live_inhouse_receipts_readonly(tmp_path: Path) -> None:
    """Verify synthesis against live /data/imm_v1_41_inhouse_run receipts without mutating /data."""
    if not LIVE_RUN_DIR.is_dir():
        return

    # Copy live receipts into tmp_path so live /data is strictly untouched by pytest
    r_copy = tmp_path / "live_copy"
    s2_copy = r_copy / "stage2_h150m"
    pub_copy = tmp_path / "public_live_copy"
    r_copy.mkdir(parents=True, exist_ok=True)
    s2_copy.mkdir(parents=True, exist_ok=True)

    for src in LIVE_RUN_DIR.glob("*.json"):
        if src.name == "v1_41_gate_scoreboard.json":
            continue
        (r_copy / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    if LIVE_S2_DIR.is_dir():
        for src in LIVE_S2_DIR.glob("*.json"):
            (s2_copy / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    sb = build_and_write_v141_scoreboard(r_copy, s2_copy, pub_copy)
    raw_txt = (pub_copy / "v1_41_gate_scoreboard.json").read_text(encoding="utf-8")
    assert "/home/" not in raw_txt
    assert sb["signed_by_model"] == SIGNED_BY_MODEL
    assert len(sb["gates"]) == 9

    gates_by_id = {g["gate_id"]: g for g in sb["gates"]}
    assert gates_by_id["G-A1"]["overall_status"] == "FAIL"
    assert gates_by_id["G-A3"]["stage1_xl10m"]["status"] == "PASS"
    assert gates_by_id["G-A3"]["stage2_h150m"]["status"] == "FAIL"
    assert gates_by_id["G-B1"]["stage1_xl10m"]["status"] == "PASS"
    assert gates_by_id["G-B2"]["stage2_h150m"]["status"] == "PASS"
    assert gates_by_id["G-D1"]["stage2_h150m"]["status"] == "PASS"
    assert gates_by_id["G-D2"]["stage2_h150m"]["status"] == "PASS"
    assert gates_by_id["G-D3"]["stage2_h150m"]["status"] == "PASS"

    assert sb["o1_state_bytes"]["within_budget"] is True
    assert sb["o1_state_bytes"]["current_bytes"] <= O1_STATE_BYTES_MAX_H150M
    assert sb["e_ext_ring"]["active_slots"] == 256
    assert sb["spd8_calibration"]["stored_vs_unseen_auroc"] >= 0.85
    assert sb["spd8_calibration"]["mean_d_m_sq"] is not None
    assert sb["state_packet_handoff"]["crc32_ok"] is True
    assert sb["state_packet_handoff"]["int8_ppl_drift_pct"] <= 3.0
    assert sb["state_packet_handoff"]["int4_ppl_drift_pct"] <= 7.5

    quarantined_mods = {q["module"] for q in sb["quarantined_modules"]}
    promoted_mods = {p["module"] for p in sb["promoted_modules"]}
    assert "block_associative_spd8_k2" in quarantined_mods
    assert "SinglePassWSDStreamer + wsd_lr_multiplier" not in promoted_mods
    assert "BoundedEExtRing (M=256, BF16)" in promoted_mods
    assert (pub_copy / "packet_health_telemetry.json").is_file()
    if (s2_copy / "packet_health_telemetry.json").is_file():
        assert (pub_copy / "stage2_h150m" / "packet_health_telemetry.json").is_file()
    if sb["spd8_calibration"]["mean_tr_sigma"] is not None:
        assert sb["spd8_calibration"]["mean_tr_sigma"] > 0.0
    if sb["spd8_calibration"]["mean_d_m_sq"] is not None:
        assert sb["spd8_calibration"]["mean_d_m_sq"] > 0.0


def main() -> None:
    test_ast_zero_crutch_zero_violations()
    test_h150m_o1_state_bytes_within_budget()
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        test_selective_promotion_quarantine_and_zero_home_leaks(tp / "case1")
        test_zero_float_preservation_and_c1_spd8_fallback(tp / "case_zero")
        test_all_pass_promotion_and_cli(tp / "case2")
        test_compatibility_with_live_inhouse_receipts_readonly(tp / "case3")
    print(json.dumps({"tests_passed": 6, "passed": True, "signed_by_model": SIGNED_BY_MODEL}, indent=2))


if __name__ == "__main__":
    main()
