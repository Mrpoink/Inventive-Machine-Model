"""CPU-only verification suite for IMM v1.40 Track 2 (Zero-Crutch SFT) & Track 3 (H_150M Fast)."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    if _env_k not in os.environ:
        os.environ[_env_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch
import torch.nn.functional as F

from imm_v1_38_stage_e.chat_session_cli import run_chat_cli_turn
from imm_v1_40_zero_crutch import BOS_ID, SIGNED_BY_MODEL
from imm_v1_40_zero_crutch.models_1_40 import build_v140_model, enforce_strict_fp32_v140
from imm_v1_40_zero_crutch.napkin_150m_and_kernels import _ast_check_file
from imm_v1_40_zero_crutch.run_stage_e_v1_40_fast import build_v140_queue_plan
from imm_v1_40_zero_crutch.triton_kernels_1_40 import fused_linear_marginal_ce

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PKG_DIR = Path(__file__).resolve().parent
SFT_SMOKE_DIR = Path("/tmp/v140_sft_smoke")
CERT_SMOKE_DIR = Path("/tmp/v140_cert_smoke")


def _subproc_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "4"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    return env


def _assert_no_home_text(text: str, label: str) -> None:
    needle = "/ho" + "me/"
    assert needle not in text, f"Sanitization leak in {label}"


def test_1_ast_zero_crutch_all_v140_files() -> None:
    """N1 AST zero-crutch scan across ALL .py files in python/imm_v1_40_zero_crutch/."""
    py_files = sorted(PKG_DIR.glob("*.py"))
    assert len(py_files) >= 5, f"Expected >=5 files in {PKG_DIR}, got {len(py_files)}"
    all_violations: list[str] = []
    for fp in py_files:
        violations = _ast_check_file(fp)
        if fp.name == "napkin_150m_and_kernels.py":
            # Verifier file uses FP64/min/max/round only for N0 formatting & FP64 reference parity;
            # still enforce zero crutch symbols & zero scaffold ops.
            violations = [
                v for v in violations
                if not any(v.endswith(sfx) for sfx in (".float64", "name min", "name max", "name round"))
            ]
        all_violations.extend(violations)
    assert all_violations == [], f"Zero-crutch AST violations: {all_violations}"


def test_2_k3_probability_conservation_and_zero_double_counting() -> None:
    """Verify exp(-L_span) <= 1.0 and zero interior-subword double-counting in K3."""
    enforce_strict_fp32_v140()
    torch.manual_seed(140)
    n_rows, d_dim, v_base, k_ext = 16, 32, 256, 4
    h = torch.randn(n_rows, d_dim) * 0.6
    eb = torch.randn(v_base, d_dim) * 0.2
    ee = torch.randn(k_ext, d_dim) * 0.2
    tgt = torch.randint(4, v_base, (n_rows,))
    # Intentionally set ce_mask=True on interior span positions [2:5] & [9:11]
    ce_m = torch.ones(n_rows, dtype=torch.bool)
    sp_pos = torch.tensor([2, 9], dtype=torch.long)
    sp_ext = torch.tensor([v_base + 0, v_base + 2], dtype=torch.long)
    sp_sub = torch.tensor([[10, 20, 30], [40, 50, 0]], dtype=torch.long)
    sp_len = torch.tensor([3, 2], dtype=torch.long)

    loss_k3 = fused_linear_marginal_ce(
        h, eb, tgt, ce_m, emb_ext=ee,
        span_start_pos=sp_pos, span_ext_ids=sp_ext, span_sub_ids=sp_sub, span_sub_lens=sp_len,
        lm_scale=0.5, v_tile=64, debug_fp32=True,
    )

    e_tot = torch.cat([eb, ee], dim=0)
    lp = F.log_softmax((h @ e_tot.t()) * 0.5, dim=-1)
    ce_ref_mask = ce_m.clone()
    ce_ref_mask[2:5] = False
    ce_ref_mask[9:11] = False
    ce_sum = (-lp[torch.arange(n_rows), tgt] * ce_ref_mask.to(torch.float32)).sum()
    ls0 = torch.logaddexp(lp[2, v_base + 0], lp[2, 10] + lp[3, 20] + lp[4, 30])
    ls1 = torch.logaddexp(lp[9, v_base + 2], lp[9, 40] + lp[10, 50])
    loss_ref = (ce_sum - ls0 - ls1) / (ce_ref_mask.to(torch.float32).sum() + 2.0)

    rel_err = float((loss_k3 - loss_ref).abs().item()) / (float(loss_ref.abs().item()) + 1e-8)
    assert rel_err <= 1e-5, f"K3 zero-double-counting mismatch: rel_err={rel_err}"

    # Verify exp(-L_span) <= 1.0 across 64 random vectors
    ce_off = torch.zeros(3, dtype=torch.bool)
    for i in range(64):
        hi = torch.randn(3, d_dim) * 1.3
        l_sp = fused_linear_marginal_ce(
            hi, eb, torch.zeros(3, dtype=torch.long), ce_off, emb_ext=ee,
            span_start_pos=torch.tensor([0], dtype=torch.long),
            span_ext_ids=torch.tensor([v_base + (i % k_ext)], dtype=torch.long),
            span_sub_ids=torch.tensor([[10 + i, 20 + i, 30 + i]], dtype=torch.long),
            span_sub_lens=torch.tensor([3], dtype=torch.long),
            lm_scale=1.0, v_tile=64, debug_fp32=True,
        )
        p_span = float(torch.exp(-l_sp).item())
        assert p_span <= 1.0 + 1e-5, f"Probability conservation violated: exp(-L_span)={p_span}"


def test_3_sft_smoke_warm_transfer_and_cli_autodetect() -> None:
    """Run run_zero_crutch_v_plus_1_sft --smoke into /tmp/v140_sft_smoke & test CLI v1.40 autodetect."""
    if SFT_SMOKE_DIR.exists():
        shutil.rmtree(SFT_SMOKE_DIR)

    v139_m1m_ckpt = Path("/data/imm_v1_39_stage_e_run/jobs/e1_v139_M1M_s101/ckpts/ckpt_latest.pt")
    cmd = [
        sys.executable,
        "-m",
        "imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft",
        "--tier", "M_1M",
        "--steps", "2",
        "--device", "cpu",
        "--run-ab-control",
        "--smoke",
        "--out-dir", str(SFT_SMOKE_DIR),
    ]
    if v139_m1m_ckpt.exists():
        cmd.extend(["--init-ckpt", str(v139_m1m_ckpt)])

    proc = subprocess.run(cmd, env=_subproc_env(), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"SFT smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    _assert_no_home_text(proc.stdout, "sft_smoke_stdout")

    rep_path = SFT_SMOKE_DIR / "v1_40_zero_crutch_sft_report.json"
    ckpt_path = SFT_SMOKE_DIR / "m1m_v140_zero_crutch_chat.pt"
    assert rep_path.exists() and ckpt_path.exists()
    rep_txt = rep_path.read_text(encoding="utf-8")
    _assert_no_home_text(rep_txt, "v1_40_zero_crutch_sft_report.json")
    rep = json.loads(rep_txt)

    assert rep["schema"] == "imm_v1_40_zero_crutch_sft_report_v1"
    assert rep["signed_by_model"] == SIGNED_BY_MODEL
    assert rep["zero_grad_enforced"] is True
    assert rep["f13_stationary_mean_nll"] is None
    assert rep["o1_state_bytes"] == 140288
    assert isinstance(rep["v3_ungated_fp_rate_pct"], float)
    assert isinstance(rep["support_without_dependency_k0_ppl"], float)
    assert isinstance(rep["support_without_dependency_k_gt_0_ppl"], float)
    assert isinstance(rep["cold_l0_wipe_nll"], float)
    assert rep["support_without_dependency"]["ab_control_ran"] is True
    assert isinstance(rep["v3_ungated"]["g_birth_mean"], float)
    assert isinstance(rep["v1_emission"]["g_birth_mean"], float)
    assert isinstance(rep["p3_soren_clara"]["g_birth_mean"], float)
    assert rep["training"]["episode_tracking_stats"]["ge_2_tracked"] >= 2
    if v139_m1m_ckpt.exists():
        assert rep["init_ckpt"]["format"] == "warm_transfer_v1_39"
        assert rep["init_ckpt"]["transferred_keys"] >= 10

    # Verify chat_session_cli auto-detects v1.40 checkpoint, mints via g_birth * BirthHead, and cold-wipes L0
    sess_dir = SFT_SMOKE_DIR / "cli_sessions"
    r1 = run_chat_cli_turn(
        session_id="v140_smoke_sess",
        message="Define Soren_K7 as primary lead.",
        ckpt_path=ckpt_path,
        fallback_base_ckpt=None,
        sessions_dir=sess_dir,
        max_new_tokens=16,
        temperature=0.0,
        device_str="cpu",
        mint_term="Soren_K7",
    )
    assert r1["model_stage"] == "v1_40_zero_crutch_sft"
    assert r1["o1_state_bytes"] == 140288
    assert r1["total_minted_tokens"] == 1
    assert r1["minted_tokens"][0]["piece"] == "Soren_K7"

    r2 = run_chat_cli_turn(
        session_id="v140_smoke_sess",
        message="Who is Soren_K7?",
        ckpt_path=ckpt_path,
        fallback_base_ckpt=None,
        sessions_dir=sess_dir,
        max_new_tokens=16,
        temperature=0.0,
        device_str="cpu",
        wipe_l0_recover=True,
    )
    assert r2["turn_index"] == 2
    assert r2["l0_wipe_recovery_used"] is True
    assert r2["f13_recovery_applied"] is False
    assert r2["l0_norm_after"] == 0.0
    assert r2["total_minted_tokens"] == 1

    # Verify <EOS>bad and role-header injection return rc=2 in chat_session_cli --mint-term
    for bad_term in ("<EOS>bad", "<asst>x", "User: evil"):
        bad_cli = subprocess.run(
            [
                sys.executable,
                "-m",
                "imm_v1_38_stage_e.chat_session_cli",
                "--session-id=bad_cli_sess",
                "--message=hello",
                f"--checkpoint={ckpt_path}",
                f"--sessions-dir={sess_dir}",
                f"--mint-term={bad_term}",
                "--device=cpu",
            ],
            env=_subproc_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_cli.returncode == 2, f"Expected rc=2 for chat_session_cli --mint-term={bad_term!r}, got {bad_cli.returncode}"

    # Verify run_zero_crutch_v_plus_1_sft --mint-cli on v1.40 checkpoint + rc=2 rejection
    mint_sess_dir = SFT_SMOKE_DIR / "mint_cli_sessions"
    mint_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft",
            "--mint-cli",
            f"--checkpoint={ckpt_path}",
            f"--tok-path={REPO_ROOT / 'public' / 'data' / 'v1_38_stage_e' / 'tokenizer_1_38_bpe16k.json'}",
            f"--sessions-dir={mint_sess_dir}",
            "--session-id=v140_mint_live",
            "--term=Zeph_B3",
            "--definition=Zero-crutch scheduler node",
            "--device=cpu",
        ],
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert mint_ok.returncode == 0, f"--mint-cli failed:\nSTDOUT:\n{mint_ok.stdout}\nSTDERR:\n{mint_ok.stderr}"
    _assert_no_home_text(mint_ok.stdout, "v140_mint_cli_stdout")
    m_json = json.loads(mint_ok.stdout)
    for req_key in (
        "ok", "token_id", "term", "captured_head", "captured_booth", "g_birth_score",
        "nearest_neighbors", "total_minted_tokens", "ext_vocab_bytes", "o1_state_bytes",
        "zero_grad_enforced", "latency_ms", "signed_by_model",
    ):
        assert req_key in m_json, f"Missing key {req_key} in --mint-cli output"
    assert m_json["ok"] is True
    assert m_json["term"] == "Zeph_B3"
    assert m_json["zero_grad_enforced"] is True
    assert m_json["signed_by_model"] == SIGNED_BY_MODEL
    assert m_json["o1_state_bytes"] == 140288

    for bad_t in ("<EOS>bad", "<eos>", "Assistant: hijack"):
        mint_bad = subprocess.run(
            [
                sys.executable,
                "-m",
                "imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft",
                "--mint-cli",
                f"--checkpoint={ckpt_path}",
                f"--sessions-dir={mint_sess_dir}",
                "--session-id=v140_mint_bad",
                f"--term={bad_t}",
                "--definition=invalid test",
                "--device=cpu",
            ],
            env=_subproc_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert mint_bad.returncode == 2, f"Expected rc=2 for --mint-cli term={bad_t!r}, got {mint_bad.returncode}"


def test_4_certify_150m_smoke_and_plan_json() -> None:
    """Run run_stage_e_v1_40_fast --certify-150m --smoke into /tmp/v140_cert_smoke & verify 0.0 SIGKILL diff."""
    if CERT_SMOKE_DIR.exists():
        shutil.rmtree(CERT_SMOKE_DIR)

    plan = build_v140_queue_plan()
    plan_txt = json.dumps(plan)
    _assert_no_home_text(plan_txt, "v140_plan_json")
    job_ids = [j["job_id"] for j in plan["jobs"]]
    assert job_ids == [
        "sft_v140_XL10M_zero_crutch",
        "e1_v140_H150M_pretrain",
        "sft_v140_H150M_zero_crutch_chat",
    ]
    assert "/data/imm_v1_40_h150m_chat_sft" in plan["jobs"][2]["cmd"]

    cmd = [
        sys.executable,
        "-m",
        "imm_v1_40_zero_crutch.run_stage_e_v1_40_fast",
        "--certify-150m",
        "--smoke",
        "--device", "cpu",
        "--out-dir", str(CERT_SMOKE_DIR),
    ]
    proc = subprocess.run(cmd, env=_subproc_env(), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Certify 150M smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    _assert_no_home_text(proc.stdout, "certify_150m_stdout")

    cert_path = CERT_SMOKE_DIR / "h150m_certify_report.json"
    assert cert_path.exists()
    cert_txt = cert_path.read_text(encoding="utf-8")
    _assert_no_home_text(cert_txt, "h150m_certify_report.json")
    cert = json.loads(cert_txt)

    assert cert["schema"] == "imm_v1_40_h150m_certify_report_v1"
    assert cert["signed_by_model"] == SIGNED_BY_MODEL
    assert cert["status"] == "CPU_SMOKE_ONLY_PENDING_GPU"
    assert cert["model"] == "H_150M"
    assert cert["o1_state_bytes"] == 2515968
    assert cert["peak_vram_gib"] is None
    assert cert["vram_gib"] is None
    assert cert["vram_under_9_5_gib_pass"] is None
    assert cert["vram_gate_pass"] is None
    assert cert["gates_passed"] is None
    assert cert["cpu_smoke_gates_passed"] is True
    assert cert["checkpoint_reload_diff"] == 0.0
    assert cert["sigkill_resume_diff"] == 0.0
    assert (CERT_SMOKE_DIR / "certify_h150m_sft" / "h150m_v140_zero_crutch_chat.pt").exists()
    assert "single_rtx_5070" in cert["projected_wall_clock_hours"]
    assert "dual_gpu_70_30_asymmetric" in cert["projected_wall_clock_hours"]


def main() -> None:
    test_1_ast_zero_crutch_all_v140_files()
    print("[PASS] test_1_ast_zero_crutch_all_v140_files")
    test_2_k3_probability_conservation_and_zero_double_counting()
    print("[PASS] test_2_k3_probability_conservation_and_zero_double_counting")
    test_3_sft_smoke_warm_transfer_and_cli_autodetect()
    print("[PASS] test_3_sft_smoke_warm_transfer_and_cli_autodetect")
    test_4_certify_150m_smoke_and_plan_json()
    print("[PASS] test_4_certify_150m_smoke_and_plan_json")
    print(f"ALL IMM v1.40 TRACK 2 & 3 TESTS PASSED (4/4) | Signed by: {SIGNED_BY_MODEL}")


if __name__ == "__main__":
    main()
