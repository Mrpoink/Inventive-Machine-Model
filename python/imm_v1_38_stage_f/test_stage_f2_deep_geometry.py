"""CPU-Only Unit & Smoke Test Suite for IMM v1.38 Stage F2 Deep Geometry & Polarity X-Ray."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch

from imm_v1_36_scaling.models_1_36 import enforce_strict_fp32
from imm_v1_38_stage_e.e2_evaluators import compute_model_param_sha256
from imm_v1_38_stage_f import SCHEMA_POLARITY_XRAY, SCHEMA_STAGE_F2_SUMMARY, SIGNED_BY_MODEL
from imm_v1_38_stage_f.polarity_xray import POLARITY_XRAY_ALLOWED_CHECKPOINTS, run_polarity_xray
from imm_v1_38_stage_f.stage_f2_deep_geometry import (
    _aggregate_3seed_ddof1,
    probe_f9_polarity_geometry,
    probe_f10_depth_and_sink_autopsy,
    probe_f11_vertical_circuitry,
    probe_f12_spd8_ellipsoid,
    probe_f13_write_leak_and_l0_carrier,
    run_stage_f2_suite,
    verify_polarity_pairs_bpe,
)
from imm_v1_38_stage_f.tomography_core import (
    TomographyConfig,
    instrumented_forward,
    load_imm_purelm_checkpoint,
)


def test_f9_bpe_verification_stratification_and_loocv() -> None:
    """(a, b-part1) >= 56 curated pairs, 0 <UNK> tokens, explicit single/multi stratification, LOOCV zero leakage."""
    enforce_strict_fp32()
    lc = load_imm_purelm_checkpoint("stage_e_M_1M")
    verified = verify_polarity_pairs_bpe(lc)
    assert len(verified) >= 56, f"Expected >= 56 curated pairs, got {len(verified)}"
    cats = {v["category"] for v in verified}
    assert cats == {
        "boolean_logic",
        "code_structural",
        "physical_spatial",
        "epistemic_outcome",
        "contextual_held_state",
    }
    assert all(v["has_unk"] is False for v in verified)

    f9 = probe_f9_polarity_geometry(lc, smoke=True)
    assert f9["n_curated_pairs"] >= 56
    assert f9["unk_token_count"] == 0
    assert f9["bpe_verification_passed"] is True
    assert f9["n_single_token_pairs"] >= 15
    assert f9["n_multi_token_pairs"] >= 15
    assert f9["n_single_token_pairs"] + f9["n_multi_token_pairs"] == f9["n_curated_pairs"]

    sp1 = f9["space1_static_emb"]
    for key in ("all_pairs", "single_token_pairs", "multi_token_pairs"):
        assert key in sp1
        assert sp1[key]["sufficient"] is True
        assert len(sp1[key]["loocv_pca_var_explained_top1_to_5"]) == 5
        assert 0.0 <= sp1[key]["loocv_analogy_pool_acc_at1"] <= 1.0

    sp2 = f9["space2_l0_dft_wy"]
    assert sp2["negation_mean_phase_shift_rad"] >= 0.0
    assert sp2["control_mean_phase_shift_rad"] >= 0.0

    sp3 = f9["space3_l1_spd8_booths"]
    sim = sp3["simultaneous_cooccurrence"]
    assert sim["zero_position_confound_verified"] is True
    assert sim["l1_polarity_loocv_acc"] == sim["counterbalanced_l1_polarity_loocv_acc"]
    for k_acc in (
        "counterbalanced_l1_polarity_loocv_acc",
        "same_slot_l1_polarity_loocv_acc",
        "cross_order_transfer_acc",
        "loocv_linear_8d_polarity_acc_best_head",
    ):
        assert 0.0 <= sim[k_acc] <= 1.0
    sb_bal = sim["slot_balance"]
    assert sb_bal["pos_E1_count"] == f9["n_curated_pairs"]
    assert sb_bal["pos_E2_count"] == f9["n_curated_pairs"]
    assert sb_bal["neg_E1_count"] == f9["n_curated_pairs"]
    assert sb_bal["neg_E2_count"] == f9["n_curated_pairs"]
    assert len(f9["polarity_scatter"]) == f9["n_curated_pairs"]
    sc0 = f9["polarity_scatter"][0]
    assert set(sc0["static_pca_2d"].keys()) == {"pos_xy", "neg_xy"}
    assert set(sc0["l1_booth_pca_2d"].keys()) == {
        "pos_xy", "neg_xy", "pos_tr_sigma", "neg_tr_sigma", "pos_eig2d", "neg_eig2d",
        "pos_booth", "neg_booth", "l1_cos", "layer", "head",
    }


def test_f10_and_f11_depth_stratification_zero_seq_leakage() -> None:
    """(b-part2) Zero train/eval seq leakage in F10 Tuned Booth Lens + non-degenerate F10/F11 stratification."""
    lc = load_imm_purelm_checkpoint("stage_e_M_1M")
    f10, _ = probe_f10_depth_and_sink_autopsy(lc, smoke=True)
    assert f10["zero_seq_leakage_verified"] is True
    assert f10["train_seq_count"] >= 4 and f10["eval_seq_count"] >= 4
    stages = f10["depth_stage_tuned_lens"]
    for req_st in ("stem", "l0_rot", "layers.0_kv", "layers.0_lie", "layers.0_ffn"):
        assert req_st in stages
        assert stages[req_st]["tuned_kl_to_final"] <= stages[req_st]["raw_kl_to_final"] + 1e-6

    assert len(f10["cabinet_matrix"]) == int(lc.model.layers[0].h_cab)
    for row in f10["cabinet_matrix"]:
        assert len(row["booths"]) == 8
        assert abs(sum(b["routing_share"] for b in row["booths"]) - 1.0) < 1e-5

    f11 = probe_f11_vertical_circuitry(lc, smoke=True)
    assert f11["n_heads"] == int(lc.model.layers[0].h_cab)
    for task in ("short_bigrams", "python_scope", "long_range_p3_lambada"):
        assert task in f11["task_specialization"]
        assert len(f11["task_specialization"][task]["per_head"]) == f11["n_heads"]
    assert f11["causal_flow"]["kv_stage_l2_shift"] >= 0.0
    assert f11["causal_flow"]["lie_stage_l2_shift"] >= 0.0


def test_f12_block_diagonal_cholesky_spd_and_non_noop() -> None:
    """(c) F12 strict Cholesky SPD validity across full_8x8, block_4x4, block_2x2, diag_1x1 + non-noop logits."""
    lc = load_imm_purelm_checkpoint("stage_e_M_1M")
    x = torch.randint(4, lc.vocab_size, (1, 20))
    logits_map: dict[str, torch.Tensor] = {}

    for mode in ("full_8x8", "block_4x4", "block_2x2", "diag_1x1"):
        lg, tr = instrumented_forward(lc.model, x, TomographyConfig(mode=mode, record_per_token_cabinet=True))
        sig = tr["telemetry"]["Sigma_8x8"].to(torch.float64)
        eigs = torch.linalg.eigvalsh(sig)
        assert float(eigs.min().item()) > 0.0, f"{mode}: non-positive eigenvalue {eigs.min().item()}"
        assert not torch.isnan(sig).any() and not torch.isinf(sig).any()
        chol = torch.linalg.cholesky(sig)
        assert not torch.isnan(chol).any()
        logits_map[mode] = lg

        if mode == "block_4x4":
            idx = torch.arange(8)
            off = (idx // 4).unsqueeze(1) != (idx // 4).unsqueeze(0)
            assert float(sig[..., off].abs().max().item()) < 1e-6
        elif mode == "block_2x2":
            idx = torch.arange(8)
            off = (idx // 2).unsqueeze(1) != (idx // 2).unsqueeze(0)
            assert float(sig[..., off].abs().max().item()) < 1e-6
        elif mode == "diag_1x1":
            offdiag = sig - torch.diag_embed(torch.diagonal(sig, dim1=-2, dim2=-1))
            assert float(offdiag.abs().max().item()) < 1e-6

    assert float((logits_map["full_8x8"] - logits_map["block_4x4"]).abs().max().item()) > 1e-6
    assert float((logits_map["block_4x4"] - logits_map["block_2x2"]).abs().max().item()) > 1e-6
    assert float((logits_map["block_2x2"] - logits_map["diag_1x1"]).abs().max().item()) > 1e-6

    f12 = probe_f12_spd8_ellipsoid(lc, smoke=True)
    assert f12["cholesky_spd_ok"] is True
    for st in ("empty", "occupied", "overflowed"):
        assert len(f12["eigen_spectrum_by_occupancy"][st]["sorted_lambda_mean"]) == 8
    for mode in ("full_8x8", "block_4x4", "block_2x2", "diag_1x1"):
        assert f12["block_diagonal_knockouts"][mode]["cholesky_spd_ok"] is True


def test_f13_maha_gate_monotonicity_and_l0_recovery() -> None:
    """(d) F13 Mahalanobis threshold sweep monotonicity/non-noop + L0 recovery modes."""
    lc = load_imm_purelm_checkpoint("stage_e_M_1M")
    f13 = probe_f13_write_leak_and_l0_carrier(lc, smoke=True)
    assert len(f13["top50_distractor_tokens"]) > 0
    sweep = f13["mahalanobis_threshold_sweep"]
    assert [pt["tau"] for pt in sweep] == [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    zero_fracs = [pt["frac_writes_zeroed_haystack"] for pt in sweep]
    for a, b in zip(zero_fracs[:-1], zero_fracs[1:]):
        assert b >= a - 1e-9, f"Expected monotonic zeroed write fraction, got {zero_fracs}"
    assert zero_fracs[-1] > zero_fracs[0], "Mahalanobis threshold gate was a no-op!"

    modes_nll = f13["l0_wipe_recovery"]["modes_nll"]
    for req in ("cold_zero_l0", "stationary_mean_l0", "warmup_4tok_l0", "warmup_8tok_l0", "intact"):
        assert req in modes_nll and modes_nll[req] > 0.0


def test_ddof1_rollup_and_cli_smoke_and_polarity_xray() -> None:
    """(e, f) Zero-grad SHA-256 unchanged, ddof=1 rollup, stage_f2_deep_geometry --smoke & polarity_xray CLI."""
    t0 = time.perf_counter()
    # Verify exact ddof=1 aggregation math + categorical/string preservation
    r = _aggregate_3seed_ddof1(
        [
            {"x": 2.0, "sink_booth": 5, "explorer_head": 3, "classification": "o1_null_memory_sink_register"},
            {"x": 4.0, "sink_booth": 7, "explorer_head": 3, "classification": "active_anchor_booth"},
            {"x": 6.0, "sink_booth": 5, "explorer_head": 7, "classification": "active_anchor_booth"},
        ]
    )
    assert abs(r["x"]["mean"] - 4.0) < 1e-9
    assert abs(r["x"]["std_ddof1"] - 2.0) < 1e-9
    assert r["sink_booth"]["per_seed"] == [5, 7, 5]
    assert r["sink_booth"]["consensus_or_mode"] == 5
    assert "mean" not in r["sink_booth"]
    assert r["explorer_head"]["per_seed"] == [3, 3, 7]
    assert r["explorer_head"]["consensus_or_mode"] == 3
    assert r["classification"]["per_seed"] == [
        "o1_null_memory_sink_register",
        "active_anchor_booth",
        "active_anchor_booth",
    ]
    assert r["classification"]["consensus_or_mode"] == "active_anchor_booth"

    lc = load_imm_purelm_checkpoint("stage_e_M_1M")
    sha_before = compute_model_param_sha256(lc.model)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        cmd_f2 = [
            sys.executable,
            "-m",
            "imm_v1_38_stage_f.stage_f2_deep_geometry",
            "--out-dir",
            str(td_path),
            "--smoke",
        ]
        sub_env = dict(os.environ)
        sub_env["CUDA_VISIBLE_DEVICES"] = ""
        sub_env["OMP_NUM_THREADS"] = "4"
        proc_f2 = subprocess.run(cmd_f2, capture_output=True, text=True, check=True, env=sub_env)
        cli_f2 = json.loads(proc_f2.stdout)
        assert cli_f2["status"] == "ok"
        assert cli_f2["zero_grad_enforced"] is True
        assert cli_f2["signed_by_model"] == SIGNED_BY_MODEL
        sum_file = td_path / "stage_f2_summary.json"
        assert sum_file.exists()
        summary = json.loads(sum_file.read_text(encoding="utf-8"))
        assert summary["schema"] == SCHEMA_STAGE_F2_SUMMARY
        assert summary["checkpoints"]["stage_e_M_1M"]["meta"]["param_sha256"] == sha_before

        # polarity_xray CLI check using --pairs-json=... against cached summary_dir (< 2.5s!)
        pairs_payload = json.dumps([{"pos": "true", "neg": "false"}, {"pos": "lock", "neg": "unlock"}])
        cmd_px = [
            sys.executable,
            "-m",
            "imm_v1_38_stage_f.polarity_xray",
            "--checkpoint-id",
            "stage_e_M_1M",
            f"--pairs-json={pairs_payload}",
            "--layer",
            "0",
            "--head",
            "0",
            "--summary-dir",
            str(td_path),
        ]
        proc_px = subprocess.run(cmd_px, capture_output=True, text=True, check=True, env=sub_env)
        px_json = json.loads(proc_px.stdout)
        assert px_json["schema"] == SCHEMA_POLARITY_XRAY
        assert px_json["zero_grad_enforced"] is True
        assert px_json["signed_by_model"] == SIGNED_BY_MODEL
        assert px_json["elapsed_ms"] < 3000.0, f"polarity_xray too slow: {px_json['elapsed_ms']}ms"
        assert len(px_json["pairs"]) == 2
        assert px_json["pairs"][0]["pos"] == "true" and px_json["pairs"][0]["neg"] == "false"
        assert px_json["pairs"][0]["has_unk"] is False
        assert len(px_json["cabinet_matrix"]) == int(lc.model.layers[0].h_cab)
        assert len(px_json["cabinet_matrix"][0]["booths"]) == 8

    assert compute_model_param_sha256(lc.model) == sha_before
    assert "stage_e_XL_10M_200M_s101" in POLARITY_XRAY_ALLOWED_CHECKPOINTS
    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0, f"Full F2 test suite exceeded budget: {elapsed:.2f}s"


def test_polarity_xray_input_validation() -> None:
    """Reject NUL, >12 pairs, >48-char terms (pre-strip), and out-of-range --layer/--head; allow --help/--mode strings."""
    sub_env = dict(os.environ)
    sub_env["CUDA_VISIBLE_DEVICES"] = ""
    sub_env["OMP_NUM_THREADS"] = "4"

    def _run_cli(extra_args: list[str]) -> subprocess.CompletedProcess[str]:
        cmd = [
            sys.executable,
            "-m",
            "imm_v1_38_stage_f.polarity_xray",
            "--checkpoint-id",
            "stage_e_M_1M",
            *extra_args,
        ]
        return subprocess.run(cmd, capture_output=True, text=True, check=False, env=sub_env)

    # Valid flag-like strings via --pairs-json=... must return rc=0
    ok_proc = _run_cli(['--pairs-json=[{"pos":"--help","neg":"--mode"}]'])
    assert ok_proc.returncode == 0, f"Expected rc=0, got {ok_proc.returncode}: {ok_proc.stderr}"
    ok_json = json.loads(ok_proc.stdout)
    assert ok_json["pairs"][0]["pos"] == "--help" and ok_json["pairs"][0]["neg"] == "--mode"

    # Invalid cases must exit non-zero
    bad_cases = [
        ['--pairs-json=[{"pos":"true\\u0000","neg":"false"}]'],
        [f'--pairs-json={json.dumps([{"pos": "true", "neg": "false"} for _ in range(15)])}'],
        [f'--pairs-json={json.dumps([{"pos": "a" * 100, "neg": "b"}])}'],
        [f'--pairs-json={json.dumps([{"pos": (" " * 45) + "true", "neg": "false"}])}'],
        ['--pairs-json=[{"pos":"true","neg":"false"}]', "--layer", "999"],
        ['--pairs-json=[{"pos":"true","neg":"false"}]', "--head", "999"],
        ['--pairs-json=[{"pos":123,"neg":"false"}]'],
        ['--pairs-json=[]'],
    ]
    for args in bad_cases:
        proc = _run_cli(args)
        assert proc.returncode != 0, f"Expected non-zero exit for {args}, got rc=0"


if __name__ == "__main__":
    test_f9_bpe_verification_stratification_and_loocv()
    test_f10_and_f11_depth_stratification_zero_seq_leakage()
    test_f12_block_diagonal_cholesky_spd_and_non_noop()
    test_f13_maha_gate_monotonicity_and_l0_recovery()
    test_ddof1_rollup_and_cli_smoke_and_polarity_xray()
    test_polarity_xray_input_validation()
    print("ALL STAGE F2 DEEP GEOMETRY TESTS PASSED (100% PASS) — Signed by Gemini 4 Flash")
