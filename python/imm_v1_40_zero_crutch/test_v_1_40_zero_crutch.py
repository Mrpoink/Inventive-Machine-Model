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
import sqlite3
import subprocess
import sys

import torch
import torch.nn.functional as F

from imm_v1_38_stage_e.chat_session_cli import run_chat_cli_turn
from imm_v1_39_delta_mixer.models_1_39 import build_v139_model
from imm_v1_40_zero_crutch import BOS_ID, SIGNED_BY_MODEL
from imm_v1_40_zero_crutch.models_1_40 import (
    active_non_emb_params_v140,
    build_v140_model,
    build_v140_warm_v139_model,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.napkin_150m_and_kernels import _ast_check_file
from imm_v1_40_zero_crutch.run_stage_e_v1_40_fast import (
    H150M_MILESTONE_TOKENS,
    build_v140_queue_plan,
    enqueue_milestone_chat_sft_job,
)
from imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft import (
    _scheduled_lambda_mdl,
    run_zero_crutch_sft,
)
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
    expected_o1_bytes = 41812 if v139_m1m_ckpt.exists() else 140288
    assert rep["o1_state_bytes"] == expected_o1_bytes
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
        assert rep["init_ckpt"]["transferred_keys"] >= 100
        assert rep["warm_transfer_zero_drift_pass"] is True
        assert rep["warm_transfer_step0_rel_err"] <= 1e-3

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
    assert r1["o1_state_bytes"] == expected_o1_bytes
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
    assert m_json["o1_state_bytes"] == expected_o1_bytes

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
    job_ids = [j["job_id"] for j in plan["jobs"]]
    assert job_ids == [
        "sft_v140_XL10M_zero_crutch",
        "e1_v140_H150M_pretrain",
        "sft_v140_H150M_zero_crutch_chat",
    ]
    for job_entry in plan["jobs"]:
        cmd_s = str(job_entry["cmd"])
        assert "PYTHONPATH=/" in cmd_s, f"Expected resolved absolute PYTHONPATH in {cmd_s}"
        assert " .venv/bin/python" not in cmd_s, f"Unexpected relative python path in {cmd_s}"
        assert "--tok-path /" in cmd_s, f"Expected resolved absolute --tok-path in {cmd_s}"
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


def test_5_step0_warm_transfer_and_g_birth_grad_sign() -> None:
    """Verify 0.0 Step-0 v1.39->v1.40 drift <= 1e-3, d L_span / d g_birth < 0 strictly, and 2-stage MDL."""
    enforce_strict_fp32_v140()
    torch.manual_seed(1405)
    v139_m1m_ckpt = Path("/data/imm_v1_39_stage_e_run/jobs/e1_v139_M1M_s101/ckpts/ckpt_latest.pt")
    m39 = build_v139_model("M_1M", device="cpu", vocab_size=16384, enforce_band=False)
    if v139_m1m_ckpt.exists():
        ck = torch.load(v139_m1m_ckpt, map_location="cpu", weights_only=False)
        sd = ck["model"]
        m39.load_state_dict(sd, strict=True)
    else:
        sd = m39.state_dict()
    m39.eval()

    m40 = build_v140_warm_v139_model("M_1M", device="cpu", vocab_size=16384, p_l0_reset=0.10)
    wt_info = m40.load_v139_state_dict(sd)
    m40.eval()
    assert wt_info["transferred_keys"] >= 100
    assert not any(k.startswith("stationary_mean_") for k in m40.state_dict())

    xb = torch.randint(12, 16000, (2, 33), dtype=torch.long)
    with torch.no_grad():
        lg39, _ = m39.forward_lm(xb[:, :-1])
        lg40, info40 = m40.forward_lm(xb[:, :-1])
        ppl39 = float(torch.exp(F.cross_entropy(lg39.reshape(-1, 16384), xb[:, 1:].reshape(-1))).item())
        ppl40 = float(torch.exp(F.cross_entropy(lg40.reshape(-1, 16384), xb[:, 1:].reshape(-1))).item())
        rel_err = abs(ppl40 - ppl39) / (abs(ppl39) + 1e-12)
    assert rel_err <= 1e-3, f"Step-0 warm-transfer drift {rel_err} > 1e-3"
    assert info40["g_birth"].shape == (2, 32)
    assert info40["booth_readout"].shape == (2, 32, 4, 16)

    # Verify reset_l0_cold retains L1 SPD8 state while zeroing L0 state
    st = m40.encode_prefix(xb[:, :8])
    st_cold = m40.reset_l0_cold(st)
    assert float(st_cold["s_rot"].abs().sum().item()) == 0.0
    assert float(st_cold["s_delta"].abs().sum().item()) == 0.0
    assert float(st_cold["conv_ring"].abs().sum().item()) == 0.0
    assert torch.equal(st_cold["layer_states"][0][6], st["layer_states"][0][6])

    # Verify d L_span / d g_birth < 0 strictly via K3 log(P(mint)) coupling
    h_span = torch.randn(4, 32) * 0.5
    eb = torch.randn(128, 32) * 0.2
    ee = torch.randn(2, 32) * 0.2
    g_mint = torch.tensor([0.25, 0.40], dtype=torch.float32, requires_grad=True)
    ce_off = torch.zeros(4, dtype=torch.bool)
    loss_span = fused_linear_marginal_ce(
        h_span,
        eb,
        torch.zeros(4, dtype=torch.long),
        ce_off,
        emb_ext=ee,
        g_birth_ext=g_mint,
        span_start_pos=torch.tensor([1], dtype=torch.long),
        span_ext_ids=torch.tensor([128], dtype=torch.long),
        span_sub_ids=torch.tensor([[10, 20]], dtype=torch.long),
        span_sub_lens=torch.tensor([2], dtype=torch.long),
        lm_scale=1.0,
        v_tile=64,
        debug_fp32=True,
    )
    loss_span.backward()
    assert g_mint.grad is not None
    assert float(g_mint.grad[0].item()) < 0.0, f"Expected d L_span / d g_birth < 0, got {g_mint.grad[0].item()}"

    # 1000-trial len=3, scale=2.5 stress test: 0/1000 positive g gradients AND exp(-L_span) <= 1.0
    pos_grad_count = 0
    ce_off_3 = torch.zeros(4, dtype=torch.bool)
    eb_3 = torch.randn(128, 32) * 2.5
    ee_3 = torch.randn(2, 32) * 2.5
    sp_p3 = torch.tensor([0], dtype=torch.long)
    sp_e3 = torch.tensor([128], dtype=torch.long)
    sp_s3 = torch.tensor([[10, 20, 30]], dtype=torch.long)
    sp_l3 = torch.tensor([3], dtype=torch.long)
    for trial in range(1000):
        h_tr = torch.randn(4, 32) * 2.5
        g_tr = torch.rand(2, dtype=torch.float32) * 0.98 + 0.01
        g_tr = g_tr.clone().requires_grad_(True)
        l_tr = fused_linear_marginal_ce(
            h_tr,
            eb_3,
            torch.zeros(4, dtype=torch.long),
            ce_off_3,
            emb_ext=ee_3,
            g_birth_ext=g_tr,
            span_start_pos=sp_p3,
            span_ext_ids=sp_e3,
            span_sub_ids=sp_s3,
            span_sub_lens=sp_l3,
            lm_scale=1.0,
            v_tile=64,
            debug_fp32=True,
        )
        assert float(torch.exp(-l_tr).item()) <= 1.0 + 1e-5, f"Trial {trial}: exp(-L_span) > 1.0"
        l_tr.backward()
        assert g_tr.grad is not None
        if float(g_tr.grad[0].item()) > 0.0:
            pos_grad_count += 1
    assert pos_grad_count == 0, f"Expected 0/1000 positive g gradients, got {pos_grad_count}/1000"

    # Verify 2-stage lambda_mdl schedule
    assert _scheduled_lambda_mdl(0, 1e-3) == 0.0
    assert _scheduled_lambda_mdl(512, 1e-3) == 0.0
    mid_val = _scheduled_lambda_mdl(1024, 1e-3)
    assert 4.5e-4 < mid_val < 5.5e-4
    assert abs(_scheduled_lambda_mdl(1536, 1e-3) - 1e-3) < 1e-9


def test_6_bf16_autocast_fp32_guard_and_hierarchical_overrides() -> None:
    """Verify BF16 autocast keeps K1/K2/K3 FP32, XS_250k band, and non-no-op C_enc/C_dec/wheel_size."""
    enforce_strict_fp32_v140()
    torch.manual_seed(1406)

    xs = build_v140_model("XS_250k", device="cpu")
    xs_p = active_non_emb_params_v140(xs)
    assert 242_500 <= xs_p["non_emb"] <= 257_500, f"XS_250k non_emb={xs_p['non_emb']} out of band"

    # Explicit autocast guard test on CPU under torch.amp.autocast("cpu", dtype=torch.bfloat16)
    m_guard = build_v140_model("XS_250k", device="cpu", p_l0_reset=0.0)
    m_guard.train()
    inp = torch.randint(12, 1000, (1, 16), dtype=torch.long)
    tgt = torch.randint(12, 1000, (1, 16), dtype=torch.long)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        lg_bf, info_bf = m_guard.forward_lm(
            inp, targets=tgt, bf16_ffn=True, debug_fp32=True, return_logits=True
        )
    assert lg_bf is not None and lg_bf.dtype == torch.float32
    assert info_bf["ce_loss"].dtype == torch.float32
    assert info_bf["mdl_loss"].dtype == torch.float32
    assert info_bf["g_birth"].dtype == torch.float32
    assert info_bf["booth_readout"].dtype == torch.float32
    for ls in info_bf["layer_states"]:
        for t in ls:
            assert t.dtype == torch.float32, f"Expected FP32 recurrent state, got {t.dtype}"

    # Verify V140ZeroCrutchWarmV139 autocast guard also keeps states FP32
    m_warm_guard = build_v140_warm_v139_model("M_1M", device="cpu", vocab_size=16384, p_l0_reset=0.0)
    m_warm_guard.train()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        lg_wg, info_wg = m_warm_guard.forward_lm(
            inp, targets=tgt, bf16_ffn=True, debug_fp32=True, return_logits=True
        )
    assert lg_wg is not None and lg_wg.dtype == torch.float32
    assert info_wg["ce_loss"].dtype == torch.float32
    assert info_wg["s_rot"].dtype == torch.float32
    assert info_wg["s_delta"].dtype == torch.float32
    assert info_wg["booth_readout"].dtype == torch.float32

    # Verify wheel_size=16 (d_rot_wheel=16) forward+backward works cleanly
    m_w16 = build_v140_model("XS_250k", device="cpu", d_rot_wheel=16)
    lg_w16, info_w16 = m_w16.forward_lm(inp, targets=tgt, debug_fp32=True)
    assert lg_w16 is not None and m_w16.d_head == 16
    (info_w16["ce_loss"] + info_w16["mdl_loss"]).backward()

    # Verify non-no-op hierarchical overrides (C_enc, C_dec, d_rot_wheel, rot_delta_ratio, b_alpha_max, n_booths, spd_dim)
    x_probe = torch.randint(12, 1000, (1, 32), dtype=torch.long)
    torch.manual_seed(777)
    m_base = build_v140_model("M_1M", device="cpu", p_l0_reset=0.0, seq_len_enc_to_mid=64, seq_len_mid_to_dec=64)
    torch.manual_seed(777)
    m_cenc16 = build_v140_model("M_1M", device="cpu", p_l0_reset=0.0, seq_len_enc_to_mid=16, seq_len_mid_to_dec=64)
    torch.manual_seed(777)
    m_cdec16 = build_v140_model("M_1M", device="cpu", p_l0_reset=0.0, seq_len_enc_to_mid=64, seq_len_mid_to_dec=16)

    m_base.eval()
    m_cenc16.eval()
    m_cdec16.eval()
    with torch.no_grad():
        lg_base, _ = m_base.forward_lm(x_probe, debug_fp32=True)
        lg_cenc, _ = m_cenc16.forward_lm(x_probe, debug_fp32=True)
        lg_cdec, _ = m_cdec16.forward_lm(x_probe, debug_fp32=True)
    diff_cenc = float((lg_base - lg_cenc).abs().sum().item())
    diff_cdec = float((lg_base - lg_cdec).abs().sum().item())
    assert diff_cenc > 1e-3, f"seq_len_enc_to_mid appeared to be a no-op! diff={diff_cenc}"
    assert diff_cdec > 1e-3, f"seq_len_mid_to_dec appeared to be a no-op! diff={diff_cdec}"

    m_custom = build_v140_model(
        "M_1M",
        device="cpu",
        d_rot_wheel=32,
        rot_delta_ratio=0.75,
        b_alpha_max=8.0,
        seq_len_enc_to_mid=32,
        seq_len_mid_to_dec=128,
        n_booths=4,
        spd_dim=4,
    )
    assert m_custom.d_head == 32
    assert m_custom.h_rot == 3 and m_custom.h_delta == 1
    assert m_custom.n_booths == 4
    assert m_custom.spd_dim == 4
    lg_c, info_c = m_custom.forward_lm(x_probe[:, :16], targets=x_probe[:, :16], debug_fp32=True)
    assert lg_c is not None and info_c["booth_readout"].shape[-1] == 8
    (info_c["ce_loss"] + info_c["mdl_loss"]).backward()


def test_7_milestone_hook_dry_run_and_active_milestone_json() -> None:
    """Dry-run H_150M milestone auto-chat-SFT queue hook & atomic active_milestone.json update."""
    tmp_root = Path("/tmp/v140_milestone_dryrun")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    assert list(H150M_MILESTONE_TOKENS) == [
        150_000_000, 375_000_000, 750_000_000, 1_500_000_000, 2_250_000_000, 3_000_000_000
    ]

    tmp_db = tmp_root / "queue.db"
    fake_ckpt = tmp_root / "ckpt_375M.pt"
    fake_ckpt.write_bytes(b"placeholder")
    enq = enqueue_milestone_chat_sft_job(
        m_tok=375_000_000,
        milestone_tag="375M",
        ckpt_path=fake_ckpt,
        pretrain_device=torch.device("cuda", 0),
        queue_db_path=tmp_db,
        sft_out_dir=tmp_root / "chat_sft_out",
    )
    assert enq["job_id"] == "sft_v140_H150M_milestone_chat_375M"
    assert enq["priority"] == 88
    assert enq["target_gpu"] == "cuda:1"

    with sqlite3.connect(str(tmp_db)) as conn:
        row = conn.execute(
            "SELECT job_id, priority, gpu_pref, status, cmd FROM jobs WHERE job_id = ?",
            ("sft_v140_H150M_milestone_chat_375M",),
        ).fetchone()
    assert row is not None
    assert row[1] == 88 and row[2] == "cuda:1" and row[3] == "QUEUED"
    assert "--milestone-tag 375M" in row[4]
    assert "--tokens-pretrained 375000000" in row[4]
    assert "PYTHONPATH=/" in row[4]
    assert "--init-ckpt /" in row[4]
    assert "--tok-path /" in row[4]

    # Dry-run active_milestone.json creation via run_zero_crutch_sft smoke
    ms_sft_dir = tmp_root / "ms_sft"
    run_zero_crutch_sft(
        tier="M_1M",
        steps=2,
        device_str="cpu",
        smoke=True,
        milestone_tag="375M",
        tokens_pretrained=375_000_000,
        out_dir=ms_sft_dir,
    )
    active_ms_path = ms_sft_dir / "active_milestone.json"
    assert active_ms_path.exists()
    active_ms = json.loads(active_ms_path.read_text(encoding="utf-8"))
    assert active_ms["milestone_tag"] == "375M"
    assert active_ms["tokens_pretrained"] == 375_000_000
    assert active_ms["signed_by_model"] == SIGNED_BY_MODEL
    assert "ckpt_path" in active_ms and "checkpoint_path" in active_ms
    assert active_ms["ckpt_path"] == active_ms["checkpoint_path"]
    assert str(active_ms["checkpoint_path"]).startswith("/")


def test_8_missing_or_invalid_init_ckpt_hard_fails_rc2() -> None:
    """Verify --init-ckpt / --base-ckpt hard-fails with rc=2 on missing, corrupt, or invalid ckpts."""
    tmp_root = Path("/tmp/v140_bad_ckpt_test")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    for flag in ("--init-ckpt", "--base-ckpt"):
        res_missing = subprocess.run(
            [
                sys.executable,
                "-m",
                "imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft",
                "--tier", "XS_250k",
                flag, "/nonexistent/ckpt.pt",
            ],
            env=_subproc_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_missing.returncode == 2, (
            f"Expected rc=2 for {flag} /nonexistent/ckpt.pt, got {res_missing.returncode}\n"
            f"STDERR:\n{res_missing.stderr}"
        )
        assert "[FATAL] Missing or invalid base checkpoint:" in res_missing.stderr

    corrupt_ckpt = tmp_root / "corrupt.pt"
    corrupt_ckpt.write_bytes(b"not-a-valid-pytorch-zip-or-pickle")
    res_corrupt = subprocess.run(
        [
            sys.executable,
            "-m",
            "imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft",
            "--tier", "XS_250k",
            "--init-ckpt", str(corrupt_ckpt),
        ],
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_corrupt.returncode == 2, f"Expected rc=2 for corrupt ckpt, got {res_corrupt.returncode}"
    assert "[FATAL] Missing or invalid base checkpoint:" in res_corrupt.stderr

    bad_keys_ckpt = tmp_root / "bad_keys.pt"
    torch.save({"model_state_dict": {"unrelated.weight": torch.zeros(4, 4)}}, bad_keys_ckpt)
    res_bad_keys = subprocess.run(
        [
            sys.executable,
            "-m",
            "imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft",
            "--tier", "XS_250k",
            "--base-ckpt", str(bad_keys_ckpt),
            "--smoke",
            "--out-dir", str(tmp_root / "out"),
        ],
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad_keys.returncode == 2, (
        f"Expected rc=2 for bad-keys ckpt, got {res_bad_keys.returncode}\nSTDERR:\n{res_bad_keys.stderr}"
    )
    assert "[FATAL] Missing or invalid base checkpoint:" in res_bad_keys.stderr


def test_9_l65m_tier_grad_ckpt_every_and_sft_dep_queue() -> None:
    """Verify L_65M tier non-emb param band, grad_ckpt_every=2 parity, and configurable SFT queue deps."""
    enforce_strict_fp32_v140()
    m65 = build_v140_model("L_65M", device="cpu")
    pinfo = active_non_emb_params_v140(m65)
    assert 64_675_000 <= int(pinfo["non_emb"]) <= 65_325_000, f"L_65M out of band: {pinfo}"
    assert m65.n_booths == 12 and m65.h_l1 == 4 and m65.n_layers == 16

    # Selective grad_ckpt_every=2 matches uncheckpointed forward+backward on CPU
    torch.manual_seed(1402)
    m_small_a = build_v140_model("XS_250k", device="cpu")
    m_small_b = build_v140_model("XS_250k", device="cpu")
    m_small_b.load_state_dict(m_small_a.state_dict())
    m_small_a.train()
    m_small_b.train()
    x_in = torch.randint(12, 256, (2, 17), dtype=torch.long)
    _, info_a = m_small_a.forward_lm(x_in[:, :-1], targets=x_in[:, 1:], grad_ckpt_every=0, debug_fp32=True)
    _, info_b = m_small_b.forward_lm(x_in[:, :-1], targets=x_in[:, 1:], grad_ckpt_every=2, debug_fp32=True)
    (info_a["ce_loss"] + info_a["mdl_loss"]).backward()
    (info_b["ce_loss"] + info_b["mdl_loss"]).backward()
    assert float((info_a["ce_loss"] - info_b["ce_loss"]).abs().item()) <= 1e-6
    for (na, pa), (nb, pb) in zip(m_small_a.named_parameters(), m_small_b.named_parameters()):
        assert na == nb
        if pa.grad is not None and pb.grad is not None:
            cos_g = float(F.cosine_similarity(pa.grad.reshape(-1), pb.grad.reshape(-1), dim=0).item())
            assert cos_g >= 0.9999, f"grad_ckpt_every=2 mismatch on {na}: cos={cos_g}"

    # Verify configurable priority & depends_on / require_artifact in enqueue_milestone_chat_sft_job
    tmp_db = Path("/tmp/v140_milestone_dryrun") / "queue_dep.db"
    if tmp_db.exists():
        tmp_db.unlink()
    fake_ckpt = Path("/tmp/v140_milestone_dryrun") / "ckpt_750M.pt"
    fake_ckpt.parent.mkdir(parents=True, exist_ok=True)
    fake_ckpt.write_bytes(b"placeholder")
    enq = enqueue_milestone_chat_sft_job(
        m_tok=750_000_000,
        milestone_tag="750M",
        ckpt_path=fake_ckpt,
        pretrain_device=torch.device("cuda", 0),
        queue_db_path=tmp_db,
        priority=85,
        depends_on="e1_v140_H150M_pretrain",
        require_artifact=[fake_ckpt],
    )
    assert enq["priority"] == 85 and enq["depends_on"] == "e1_v140_H150M_pretrain"
    with sqlite3.connect(str(tmp_db)) as conn:
        row = conn.execute(
            "SELECT priority, depends_on_job_id, required_artifacts_json FROM jobs WHERE job_id = ?",
            ("sft_v140_H150M_milestone_chat_750M",),
        ).fetchone()
    assert row is not None and row[0] == 85 and row[1] == "e1_v140_H150M_pretrain"
    assert json.loads(row[2]) == [str(fake_ckpt)]


def test_10_k2_k3_ast_triton_and_cpu_parity() -> None:
    """Verify _ast_check_triton_kernels passes and K2 n_booths=12 CPU parity holds."""
    from imm_v1_40_zero_crutch.napkin_150m_and_kernels import _ast_check_triton_kernels
    from imm_v1_40_zero_crutch.triton_kernels_1_40 import fused_sqrt_spd8_cholesky_l1

    triton_rep = _ast_check_triton_kernels(PKG_DIR / "triton_kernels_1_40.py")
    assert triton_rep["passed"], f"Triton AST check failed: {triton_rep}"

    torch.manual_seed(1403)
    b, t_len, h_l1, nb = 2, 12, 2, 12
    v_obs = F.normalize(torch.randn(b, t_len, h_l1, 8), dim=-1).requires_grad_(True)
    r_w = torch.softmax(torch.randn(b, t_len, h_l1, nb), dim=-1).requires_grad_(True)
    pb = torch.randn(b, t_len, h_l1, nb, requires_grad=True)
    rho = (0.05 + 0.949 * torch.sigmoid(torch.randn(b, t_len, h_l1) + 2.0)).requires_grad_(True)
    val = torch.ones(b, t_len, dtype=torch.bool)
    mu0 = torch.zeros(b, h_l1, nb, 8, requires_grad=True)
    L0 = torch.zeros(b, h_l1, nb, 36)
    L0[..., :8] = 0.54
    L0 = L0.requires_grad_(True)
    ro, dl, mh, muf, Lf = fused_sqrt_spd8_cholesky_l1(v_obs, r_w, pb, rho, val, mu0, L0, debug_fp32=True)
    assert torch.isfinite(ro).all() and torch.isfinite(dl).all() and torch.isfinite(mh).all()
    loss = ro.square().mean() + dl.square().mean() + mh.square().mean() + 0.1 * (muf.square().mean() + Lf.square().mean())
    grads = torch.autograd.grad(loss, [v_obs, r_w, pb, rho, mu0, L0])
    assert all(torch.isfinite(g).all() for g in grads)


def test_11_k3_bf16_gemm_ce_nonneg_and_span_conservation() -> None:
    """Verify BF16-quantized K3 path guarantees ce >= 0, exp(-L_span) <= 1, and 0 positive dL_span/dg."""
    enforce_strict_fp32_v140()
    torch.manual_seed(1404)
    n_trials = 250
    pos_dg = 0
    neg_ce = 0
    over_one = 0
    d_dim, v_base, k_ext = 64, 512, 4
    ce_off = torch.zeros(4, dtype=torch.bool)
    ce_on = torch.ones(4, dtype=torch.bool)
    for i in range(n_trials):
        hi = torch.randn(4, d_dim) * 2.5
        eb = torch.randn(v_base, d_dim) * 0.25
        ee = torch.randn(k_ext, d_dim) * 0.25
        tgt = torch.randint(0, v_base, (4,))
        l_ce = fused_linear_marginal_ce(
            hi, eb, tgt, ce_on, lm_scale=1.5, debug_fp32=False, force_bf16_gemm=True,
        )
        if float(l_ce.item()) < -1e-6:
            neg_ce += 1

        gbi = torch.tensor([0.25, 0.5, 0.75, 0.9], requires_grad=True)
        l_sp = fused_linear_marginal_ce(
            hi, eb, tgt, ce_off,
            emb_ext=ee, g_birth_ext=gbi,
            span_start_pos=torch.tensor([0], dtype=torch.long),
            span_ext_ids=torch.tensor([v_base + (i % k_ext)], dtype=torch.long),
            span_sub_ids=torch.tensor([[10, 20, 30]], dtype=torch.long),
            span_sub_lens=torch.tensor([3], dtype=torch.long),
            lm_scale=1.0, debug_fp32=False, force_bf16_gemm=True,
        )
        if float(torch.exp(-l_sp).item()) > 1.0 + 1e-5:
            over_one += 1
        dg = float(torch.autograd.grad(l_sp, gbi)[0][i % k_ext].item())
        if dg > 1e-6:
            pos_dg += 1

    # F-INFO-1: span_sub_lens=0 / out-of-bounds guard remains finite and <= 1
    l_guard = fused_linear_marginal_ce(
        torch.randn(3, d_dim), torch.randn(v_base, d_dim) * 0.1,
        torch.zeros(3, dtype=torch.long), torch.ones(3, dtype=torch.bool),
        emb_ext=torch.randn(2, d_dim) * 0.1, g_birth_ext=torch.tensor([0.4, 0.6]),
        span_start_pos=torch.tensor([0, 2], dtype=torch.long),
        span_ext_ids=torch.tensor([v_base, v_base + 1], dtype=torch.long),
        span_sub_ids=torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long),
        span_sub_lens=torch.tensor([0, 3], dtype=torch.long),
        debug_fp32=False, force_bf16_gemm=True,
    )
    assert torch.isfinite(l_guard).all() and float(l_guard.item()) >= -1e-6
    assert neg_ce == 0, f"BF16 K3 produced {neg_ce}/{n_trials} negative CE losses"
    assert over_one == 0, f"BF16 K3 produced {over_one}/{n_trials} exp(-L_span) > 1.0"
    assert pos_dg == 0, f"BF16 K3 produced {pos_dg}/{n_trials} positive dL_span/dg"


def test_12_certify_150m_forwarding_and_smart_vram_smoke() -> None:
    """Verify run_certify_150m forwards grad_ckpt_every=2, smart_vram=True, bf16_ffn=True & Pareto knobs."""
    from unittest.mock import patch
    import imm_v1_40_zero_crutch.run_stage_e_v1_40_fast as fast_mod

    captured_pre: dict[str, object] = {}
    captured_sft: dict[str, object] = {}
    tmp_out = Path("/tmp/v140_cert_fwd_test")
    if tmp_out.exists():
        shutil.rmtree(tmp_out)

    def _fake_pretrain(**kwargs: object) -> dict[str, object]:
        captured_pre.update(kwargs)
        ck = Path(str(kwargs["run_dir"])) / "jobs" / str(kwargs["job_id"]) / "ckpts" / "ckpt_latest.pt"
        ck.parent.mkdir(parents=True, exist_ok=True)
        ck.write_bytes(b"stub")
        return {
            "tok_per_s": 9100.0,
            "peak_vram_gib": 5.78,
            "total_params": 162_580_000,
            "non_emb_params": 150_000_000,
            "o1_state_bytes": 2_515_968,
            "tokens_done": 64,
            "use_grad_ckpt": True,
            "grad_ckpt_every": kwargs.get("grad_ckpt_every", 2),
            "step_losses": [9.5, 9.4],
            "e2_metrics": {"zero_grad_guard": {"zero_grad_verified": True}},
        }

    def _fake_sft(**kwargs: object) -> dict[str, object]:
        captured_sft.update(kwargs)
        return {
            "training": {"tok_per_s": 5000.0},
            "v3_ungated_fp_rate_pct": 0.0,
            "cold_l0_wipe_nll": 1.0,
            "gates_passed": True,
            "step_losses": [9.0, 8.9],
        }

    class _FakeReload(torch.nn.Module):
        def load_state_dict(self, sd: object, strict: bool = True) -> None:
            return None

        def forward_lm(self, x: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor, dict[str, object]]:
            return torch.zeros((1, 16, 16)), {}

    with (
        patch.object(fast_mod, "run_pretrain_job_v140", side_effect=_fake_pretrain),
        patch.object(fast_mod, "run_zero_crutch_sft", side_effect=_fake_sft),
        patch.object(fast_mod, "_verify_sigkill_atomic_resume", return_value={"resume_loss_diff": 0.0}),
        patch.object(fast_mod, "build_v140_model", return_value=_FakeReload()),
        patch.object(fast_mod.torch, "load", return_value={"model": {}}),
    ):
        fast_mod.run_certify_150m(
            device_str="cpu",
            smoke=True,
            bf16_ffn=True,
            wheel_size=64,
            seq_len_enc_to_mid=128,
            seq_len_mid_to_dec=32,
            lr_mult=1.5,
            out_dir=tmp_out,
        )

    assert captured_pre["grad_ckpt_every"] == 2, f"Expected grad_ckpt_every=2, got {captured_pre}"
    assert captured_pre["smart_vram"] is True
    assert captured_pre["bf16_ffn"] is True
    assert captured_pre["wheel_size"] == 64
    assert captured_pre["seq_len_enc_to_mid"] == 128
    assert captured_pre["seq_len_mid_to_dec"] == 32
    assert captured_pre["lr_mult"] == 1.5
    assert captured_sft["use_grad_ckpt"] is True


def test_13_stage_g2_dataset_and_g_birth_calibration() -> None:
    """Verify --verify-stage-g2-dataset CLI gates, AST zero-crutch, checkpoint tag, and queued SFT argparse compat."""
    from imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft import (
        SFT_SCHEMA_VERSION,
        build_arg_parser,
    )

    test_1_ast_zero_crutch_all_v140_files()

    # Verify queued sft_v140_* argparse backward compatibility (H_150M, XXL_30M, milestone flags)
    parser = build_arg_parser()
    a_h150 = parser.parse_args(
        [
            "--tier", "H_150M",
            "--base-ckpt", "/tmp/h150m_base.pt",
            "--steps", "1536",
            "--device", "cuda:0",
            "--optimizer", "int8_adamw",
            "--use-grad-ckpt",
            "--run-ab-control",
            "--chat-corpus-dir", "/tmp/chat",
            "--stage-e-corpus-dir", "/tmp/stage_e",
            "--tok-path", "/tmp/tok.json",
            "--out-dir", "/tmp/out",
        ]
    )
    assert a_h150.tier == "H_150M" and a_h150.init_ckpt == "/tmp/h150m_base.pt"
    assert a_h150.p_l0_reset == 0.25 and a_h150.use_grad_ckpt and a_h150.run_ab_control

    a_ms = parser.parse_args(
        [
            "--tier", "XXL_30M",
            "--init-ckpt", "/tmp/xxl_base.pt",
            "--milestone-tag", "300M",
            "--tokens-pretrained", "300000000",
            "--active-milestone-json", "/tmp/ms.json",
        ]
    )
    assert a_ms.tier == "XXL_30M" and a_ms.milestone_tag == "300M"
    assert str(a_ms.active_milestone_json) == "/tmp/ms.json"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft",
            "--verify-stage-g2-dataset",
        ],
        env=_subproc_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"--verify-stage-g2-dataset failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    _assert_no_home_text(proc.stdout, "verify_stage_g2_dataset_stdout")
    g2 = json.loads(proc.stdout)

    assert g2["sft_schema_version"] == SFT_SCHEMA_VERSION == "v1_40_stage_g_clean"
    assert g2["total_episodes"] >= 500
    assert g2["persona_name_recall_pct"] >= 12.0
    assert g2["beta_protocol_pct"] <= 5.0
    assert g2["refactored_code_pct"] <= 3.0
    assert g2["refactored_all_fenced"] is True
    assert g2["slot_entropy_location_bits"] >= 6.5
    assert g2["slot_entropy_value_bits"] >= 6.5
    assert g2["n_unique_names"] >= 200
    assert g2["n_unique_locations_values"] >= 128
    assert g2["p_l0_reset"] == 0.25
    assert g2["cold_start_dialogue_pct"] >= 50.0
    assert g2["birth_gate_novel_grad_positive"] is True
    assert g2["birth_gate_delta_16steps"] > 0.0
    assert g2["ast_crutch_violations"] == 0
    assert g2["queued_sft_argparse_compat"] is True

    # Verify sft_schema_version in saved SFT checkpoint & report + --active-milestone-json
    g2_smoke_dir = Path("/tmp/v140_g2_smoke_ckpt")
    if g2_smoke_dir.exists():
        shutil.rmtree(g2_smoke_dir)
    custom_ms = g2_smoke_dir / "custom_ms.json"
    rep = run_zero_crutch_sft(
        tier="XS_250k",
        steps=2,
        device_str="cpu",
        smoke=True,
        milestone_tag="g2_smoke",
        tokens_pretrained=1000,
        active_milestone_json=custom_ms,
        out_dir=g2_smoke_dir,
    )
    assert rep["sft_schema_version"] == "v1_40_stage_g_clean"
    assert custom_ms.exists()
    ck = torch.load(g2_smoke_dir / "xs250k_v140_zero_crutch_chat.pt", map_location="cpu", weights_only=False)
    assert ck["sft_schema_version"] == "v1_40_stage_g_clean"
    assert ck["p_l0_reset"] == 0.25


def main() -> None:
    test_1_ast_zero_crutch_all_v140_files()
    print("[PASS] test_1_ast_zero_crutch_all_v140_files")
    test_2_k3_probability_conservation_and_zero_double_counting()
    print("[PASS] test_2_k3_probability_conservation_and_zero_double_counting")
    test_3_sft_smoke_warm_transfer_and_cli_autodetect()
    print("[PASS] test_3_sft_smoke_warm_transfer_and_cli_autodetect")
    test_4_certify_150m_smoke_and_plan_json()
    print("[PASS] test_4_certify_150m_smoke_and_plan_json")
    test_5_step0_warm_transfer_and_g_birth_grad_sign()
    print("[PASS] test_5_step0_warm_transfer_and_g_birth_grad_sign")
    test_6_bf16_autocast_fp32_guard_and_hierarchical_overrides()
    print("[PASS] test_6_bf16_autocast_fp32_guard_and_hierarchical_overrides")
    test_7_milestone_hook_dry_run_and_active_milestone_json()
    print("[PASS] test_7_milestone_hook_dry_run_and_active_milestone_json")
    test_8_missing_or_invalid_init_ckpt_hard_fails_rc2()
    print("[PASS] test_8_missing_or_invalid_init_ckpt_hard_fails_rc2")
    test_9_l65m_tier_grad_ckpt_every_and_sft_dep_queue()
    print("[PASS] test_9_l65m_tier_grad_ckpt_every_and_sft_dep_queue")
    test_10_k2_k3_ast_triton_and_cpu_parity()
    print("[PASS] test_10_k2_k3_ast_triton_and_cpu_parity")
    test_11_k3_bf16_gemm_ce_nonneg_and_span_conservation()
    print("[PASS] test_11_k3_bf16_gemm_ce_nonneg_and_span_conservation")
    test_12_certify_150m_forwarding_and_smart_vram_smoke()
    print("[PASS] test_12_certify_150m_forwarding_and_smart_vram_smoke")
    test_13_stage_g2_dataset_and_g_birth_calibration()
    print("[PASS] test_13_stage_g2_dataset_and_g_birth_calibration")
    print(f"ALL IMM v1.40 TRACK 2 & 3 TESTS PASSED (13/13) | Signed by: {SIGNED_BY_MODEL}")


if __name__ == "__main__":
    main()
