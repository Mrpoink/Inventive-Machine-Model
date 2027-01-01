"""CPU-only unit tests for IMM v1.40 Stage G Behavioral & Mechanistic Chat Autopsy."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from imm_v1_40_zero_crutch import SIGNED_BY_MODEL
from imm_v1_40_zero_crutch.napkin_150m_and_kernels import _ast_check_file
from imm_v1_40_zero_crutch.stage_g_chat_autopsy import (
    G1_TOKENS_TO_INSPECT,
    G2_PHRASES,
    ORGAN_ORDER,
    run_stage_g_autopsy,
)

REQUIRED_FORK_KEYS = {
    "fork_id",
    "label",
    "transcript",
    "turn",
    "context_preview",
    "emitted_token",
    "expected_token",
    "actual_emitted_logit",
    "actual_expected_logit",
    "actual_logit_diff",
    "additivity_max_abs_err",
    "additivity_passed",
    "organs",
    "per_layer_organs",
}

REQUIRED_EXEC_KEYS = {
    "Lenin",
    "Refactoredx",
    "observatory",
    "Updated_Gender",
    "Brandhand",
    "A_lot_of_money",
    "bat_shaped",
    "mean_write_gate_zero",
    "zero_minted_tokens",
}


def test_stage_g_ast_zero_crutch() -> None:
    src = PYTHON_ROOT / "imm_v1_40_zero_crutch" / "stage_g_chat_autopsy.py"
    assert _ast_check_file(src) == []


def test_stage_g_smoke_schema_additivity_and_sanitization(tmp_path: Path) -> None:
    full_out = tmp_path / "stage_g_full.json"
    pub_out = tmp_path / "stage_g_report.json"
    t0 = time.perf_counter()
    rep = run_stage_g_autopsy(
        full_out_path=full_out,
        public_report_path=pub_out,
        smoke=True,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 45.0, f"Smoke run took too long: {elapsed:.2f}s"

    assert rep["schema"] == "imm_v1_40_stage_g_chat_autopsy_v1"
    assert rep["signed_by_model"] == SIGNED_BY_MODEL
    assert rep["zero_grad_enforced"] is True
    assert rep["smoke"] is True

    # Zero /home/ leaks in serialized JSON files
    home_needle = "/ho" + "me/"
    assert full_out.exists()
    assert pub_out.exists()
    assert home_needle not in full_out.read_text(encoding="utf-8")
    assert home_needle not in pub_out.read_text(encoding="utf-8")

    # All 6 probes present
    probes = rep["probes"]
    assert set(probes.keys()) == {"G1", "G2", "G3", "G4", "G5", "G6"}

    # G1 checks
    g1 = probes["G1"]
    assert len(g1["tokenized_strings"]) == len(G1_TOKENS_TO_INSPECT)
    assert g1["friday_session_audit"]["exists"] is True
    assert len(g1["counterfactual_wrappers"]) >= 2

    # G2 checks
    g2 = probes["G2"]
    assert len(g2["phrase_attribution"]) == len(G2_PHRASES)
    assert "train" in g2["stage_d_splits"]
    assert "entity_at_location" in g2["slot_filler_entropies"]

    # G3 checks
    g3 = probes["G3"]
    o1_bd = g3["warm_transfer_mapping"]["o1_state_bytes_breakdown"]
    assert o1_bd["v139_bytes"] == 83624
    assert o1_bd["v140_bytes"] == 88232
    assert o1_bd["delta_bytes"] == 4608
    assert len(g3["top25_most_shifted_vocab_rows"]) == 25

    # G4 checks: 8 forks, exact additivity < 1e-4
    g4 = probes["G4"]
    assert g4["all_forks_additivity_passed"] is True
    assert g4["max_additivity_abs_err"] < 1e-4
    assert len(g4["forks"]) == 8
    for fork in g4["forks"]:
        assert REQUIRED_FORK_KEYS.issubset(set(fork.keys()))
        assert fork["additivity_passed"] is True
        assert fork["additivity_max_abs_err"] < 1e-4
        assert [o["organ"] for o in fork["organs"]] == list(ORGAN_ORDER)
        sum_diff = sum(float(o["diff_push"]) for o in fork["organs"])
        assert abs(sum_diff - float(fork["actual_logit_diff"])) < 1e-3

    # G5 checks
    g5 = probes["G5"]
    assert "T1" in g5["s_delta_trajectories"]
    assert "T1.9_after_BETA_Brand_per_turn_seen" in g5["rep_pen_distortion_audit"]
    assert len(g5["counterfactual_decoding_t3"]) == 2
    assert len(g5["counterfactual_s_delta_damping_t2"]) >= 2

    # G6 checks
    g6 = probes["G6"]
    assert len(g6["turn_by_turn_telemetry"]) == 9
    assert g6["classification"]["hardcoded_zero_in_cli"] is True
    assert len(g6["causal_write_gate_rescue_test"]) >= 2

    # Executive answers
    assert REQUIRED_EXEC_KEYS.issubset(set(rep["executive_answers"].keys()))


def test_stage_g_cli_smoke(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "4"
    env["PYTHONPATH"] = str(PYTHON_ROOT)
    script = PYTHON_ROOT / "imm_v1_40_zero_crutch" / "stage_g_chat_autopsy.py"
    full_out = tmp_path / "cli_full.json"
    pub_out = tmp_path / "cli_pub.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--smoke",
            "--full-out",
            str(full_out),
            "--public-report",
            str(pub_out),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["schema"] == "imm_v1_40_stage_g_chat_autopsy_v1"
    assert summary["signed_by_model"] == SIGNED_BY_MODEL
    assert summary["zero_grad_enforced"] is True
    assert summary["g4_all_additivity_passed"] is True
    assert summary["g4_max_additivity_abs_err"] < 1e-4


def test_stage_g2_remediation_ast_report_and_smoke() -> None:
    verify_src = PYTHON_ROOT / "imm_v1_40_zero_crutch" / "stage_g_remediation_verify.py"
    assert _ast_check_file(verify_src) == []

    home_needle = "/ho" + "me/"
    pub_report = REPO_ROOT / "public" / "data" / "v1_40_zero_crutch" / "stage_g2_remediation_report.json"
    data_report = Path("/data/imm_v1_40_stage_g2_remediation_out/stage_g2_remediation_report.json")
    assert pub_report.exists(), f"Missing {pub_report}"
    assert data_report.exists(), f"Missing {data_report}"

    pub_text = pub_report.read_text(encoding="utf-8")
    data_text = data_report.read_text(encoding="utf-8")
    assert home_needle not in pub_text
    assert home_needle not in data_text

    rep = json.loads(pub_text)
    assert rep["schema"] == "imm_v1_40_stage_g2_remediation_v1"
    assert rep["signed_by_model"] == SIGNED_BY_MODEL
    assert rep["zero_grad_enforced"] is True
    assert rep["status"] == "READY"

    rc = rep["replay_checks"]
    for bool_key in (
        "zero_lenin_turn1",
        "zero_growing_money_loop",
        "zero_brandhand_mutation",
        "zero_bat_shaped_loop",
        "real_mean_write_gate_gt_035",
        "zero_4gram_loops_all_turns",
    ):
        assert rc[bool_key] is True, f"replay_checks[{bool_key}] was {rc[bool_key]}"
    assert rc["mean_write_gate_t1"] > 0.35

    rows = rep["before_after_transcripts"]
    assert len(rows) == 14
    req_turn_keys = {
        "id",
        "label",
        "prompt",
        "before_reply",
        "after_reply",
        "before_write_gate",
        "after_write_gate",
        "after_trace_sigma",
        "after_max_g_birth",
        "after_minted_tokens",
        "eos_stopped",
        "has_4gram_loop",
        "anomaly_fixed",
        "note",
    }
    for row in rows:
        assert req_turn_keys.issubset(set(row.keys()))
        assert row["before_write_gate"] == 0.0
        assert row["has_4gram_loop"] is False

    audit = rep["sft_corpus_audit"]
    assert audit["sft_schema_version"] == "v1_40_stage_g_clean"
    assert audit["ast_crutch_violations"] == 0
    assert audit["queued_sft_argparse_compat"] is True
    assert audit["refactored_all_fenced"] is True
    assert audit["birth_gate_novel_grad_positive"] is True

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "4"
    env["PYTHONPATH"] = str(PYTHON_ROOT)
    proc = subprocess.run(
        [sys.executable, str(verify_src), "--smoke"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert home_needle not in proc.stdout
    smoke_summary = json.loads(proc.stdout)
    assert smoke_summary["schema"] == "imm_v1_40_stage_g2_remediation_v1"
    assert smoke_summary["signed_by_model"] == SIGNED_BY_MODEL
    assert smoke_summary["smoke"] is True
    assert smoke_summary["ast_violations"] == 0
    assert smoke_summary["queued_sft_argparse_ok"] is True


def main() -> None:
    import tempfile

    test_stage_g_ast_zero_crutch()
    print("[PASS] test_stage_g_ast_zero_crutch")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        test_stage_g_smoke_schema_additivity_and_sanitization(p / "fn")
        print("[PASS] test_stage_g_smoke_schema_additivity_and_sanitization")
        test_stage_g_cli_smoke(p / "cli")
        print("[PASS] test_stage_g_cli_smoke")
    test_stage_g2_remediation_ast_report_and_smoke()
    print("[PASS] test_stage_g2_remediation_ast_report_and_smoke")
    print(f"ALL STAGE G AUTOPSY TESTS PASSED (4/4) | Signed by: {SIGNED_BY_MODEL}")


if __name__ == "__main__":
    main()
