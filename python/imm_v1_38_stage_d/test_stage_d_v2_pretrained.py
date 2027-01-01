"""CPU-only unit tests for Stage-D v2 pretrained loader, AST metric, D3_v2/D4_v2 & D6 provenance fixes."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import torch

from imm_v1_38_precursor.models_1_38 import build_v138_model, enforce_strict_fp32
from imm_v1_38_precursor.run_multiday_pure_lm_campaign import PG19_CORPUS_DIR, _load_pg19_memmaps
from imm_v1_38_stage_d.code_sandbox import run_python_in_sandbox
from imm_v1_38_stage_d.phase_d2_d3_d4_chat import (
    build_d3_v2_episode_turn_sequence,
    run_d3_p3_long_battery,
    run_d4_cross_session_battery,
)
from imm_v1_38_stage_d.phase_d5_code import evaluate_python_syntax
from imm_v1_38_stage_d.phase_d6_general_viability import _load_frozen_checkpoint
from imm_v1_38_stage_d.pretrained_loader import (
    STAGE_B_DIR,
    PretrainedCheckpointRequiredError,
    load_pretrained_stage_c_checkpoint,
)
from imm_v1_38_stage_d.run_stage_d_suite import main as run_stage_d_cli
from imm_v1_38_stage_d.session_persistence import init_session_state, wipe_l0_state
from imm_v1_38_stage_d.tokenizer_codec import StageDTokenizerCodec


def test_pretrained_checkpoint_gate_errors() -> None:
    enforce_strict_fp32()
    dev = torch.device("cpu")
    m = build_v138_model("arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", tier_name="XS_125k", device=dev)

    # 1. stageb_dir=None trips PretrainedCheckpointRequiredError
    raised_none = False
    try:
        load_pretrained_stage_c_checkpoint(
            m, "M_1M", "IMM-PureLM", 101, None, dev, require_pretrained=True
        )
    except PretrainedCheckpointRequiredError:
        raised_none = True
    assert raised_none, "Expected PretrainedCheckpointRequiredError for stageb_dir=None"

    # 2. Missing checkpoint dir trips PretrainedCheckpointRequiredError
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        raised_missing = False
        try:
            load_pretrained_stage_c_checkpoint(
                m, "M_1M", "IMM-PureLM", 101, td_p, dev, require_pretrained=True
            )
        except PretrainedCheckpointRequiredError:
            raised_missing = True
        assert raised_missing, "Expected PretrainedCheckpointRequiredError for missing ckpt"

        # D6 _load_frozen_checkpoint with require_pretrained=True must also raise even if d2_ckpt exists
        d2_dir = td_p / "out" / "d2_jobs" / "M_1M__IMM-PureLM__s101"
        d2_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model": m.state_dict()}, d2_dir / "ckpt_latest.pt")
        raised_d6 = False
        try:
            _load_frozen_checkpoint(
                "XS_125k",
                "IMM-PureLM",
                "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
                101,
                td_p / "out",
                dev,
                stageb_dir=td_p / "empty_sb",
                require_pretrained=True,
            )
        except PretrainedCheckpointRequiredError:
            raised_d6 = True
        assert raised_d6, "Expected D6 _load_frozen_checkpoint to reject missing Stage-C ckpt"

        # 3. Mismatched recorded PG-19 val PPL trips PretrainedCheckpointRequiredError
        fake_sb = td_p / "fake_sb"
        job_dir = fake_sb / "jobs" / "XS_125k__IMM-PureLM__s101"
        job_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model": m.state_dict(), "step": 10}, job_dir / "ckpt_latest.pt")
        (job_dir / "result.json").write_text(
            json.dumps({"final": {"step": 10, "pg19_val": {"ppl": 1.001}, "pg19_test": {"ppl": 1.001}}}),
            encoding="utf-8",
        )
        pg_mms = _load_pg19_memmaps(PG19_CORPUS_DIR)
        raised_ppl = False
        try:
            load_pretrained_stage_c_checkpoint(
                m,
                "XS_125k",
                "IMM-PureLM",
                101,
                fake_sb,
                dev,
                require_pretrained=True,
                pg_mms=pg_mms,
                verify_ppl_tol=0.05,
                eval_n_pg19=2,
            )
        except PretrainedCheckpointRequiredError:
            raised_ppl = True
        assert raised_ppl, "Expected PretrainedCheckpointRequiredError for mismatched pre-SFT PPL"

        # 4. Corrupt .pt file trips PretrainedCheckpointRequiredError
        corrupt_sb = td_p / "corrupt_sb"
        corrupt_job = corrupt_sb / "jobs" / "XS_125k__IMM-PureLM__s101"
        corrupt_job.mkdir(parents=True, exist_ok=True)
        (corrupt_job / "ckpt_latest.pt").write_bytes(b"not a valid torch zip or pickle!!")
        raised_corrupt = False
        try:
            load_pretrained_stage_c_checkpoint(
                m, "XS_125k", "IMM-PureLM", 101, corrupt_sb, dev, require_pretrained=True
            )
        except PretrainedCheckpointRequiredError:
            raised_corrupt = True
        assert raised_corrupt, "Expected PretrainedCheckpointRequiredError for corrupt .pt file"

        # 5. Mismatched-key .pt file trips PretrainedCheckpointRequiredError
        mismatch_sb = td_p / "mismatch_sb"
        mismatch_job = mismatch_sb / "jobs" / "XS_125k__IMM-PureLM__s101"
        mismatch_job.mkdir(parents=True, exist_ok=True)
        torch.save({"model": {"wrong_key": torch.zeros(2)}, "step": 5}, mismatch_job / "ckpt_latest.pt")
        raised_mismatch = False
        try:
            load_pretrained_stage_c_checkpoint(
                m, "XS_125k", "IMM-PureLM", 101, mismatch_sb, dev, require_pretrained=True
            )
        except PretrainedCheckpointRequiredError:
            raised_mismatch = True
        assert raised_mismatch, "Expected PretrainedCheckpointRequiredError for mismatched-key .pt file"

        # 6. Legacy CLI --phase D1/D2/D5/D6 --require-pretrained without --stageb-dir must raise
        for legacy_phase in ("D1", "D2", "D5", "D6"):
            raised_cli = False
            try:
                run_stage_d_cli(
                    ["--phase", legacy_phase, "--tier", "XS_125k", "--device", "cpu", "--out-dir", str(td_p / "cli"), "--require-pretrained"]
                )
            except PretrainedCheckpointRequiredError:
                raised_cli = True
            assert raised_cli, f"Expected --phase {legacy_phase} --require-pretrained to require --stageb-dir"


def test_real_stage_c_checkpoints_cpu_and_m1m_ppl() -> None:
    enforce_strict_fp32()
    dev = torch.device("cpu")
    cand = "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1"
    pg_mms = _load_pg19_memmaps(PG19_CORPUS_DIR)

    for tier in ("M_1M", "XL_10M", "XXL_30M"):
        m = build_v138_model(cand, tier_name=tier, device=dev)
        meta = load_pretrained_stage_c_checkpoint(
            m,
            tier,
            "IMM-PureLM",
            101,
            STAGE_B_DIR,
            dev,
            require_pretrained=True,
            pg_mms=(pg_mms if tier == "M_1M" else None),
            verify_ppl_tol=0.05,
            eval_n_pg19=64,
        )
        assert meta is not None
        assert meta["strict_load"] is True
        assert len(str(meta["sha256"])) == 64
        assert int(meta["stageb_step"]) > 0
        assert float(meta["stage_c_val_ppl"]) > 1.0
        assert "/home/" not in str(meta["ckpt_path_readonly"])
        if tier == "M_1M":
            assert meta["pre_sft_val_ppl"] is not None
            assert float(meta["stage_c_ppl_rel_diff"]) <= 0.05
        del m


def test_evaluate_python_syntax_non_trivial() -> None:
    bad_cases = [
        "",
        "   \n",
        "   \npass",
        "# comment",
        "0",
        '"docstring"',
        "def broken(:\n  pass",
        "def f(x):\n    pass",
        "def f(x):\n    ...",
        "def f(x):\n    'doc'",
        "class A:\n    pass",
        "if True:\n    pass",
        "for _ in [1]:\n    pass",
    ]
    for src in bad_cases:
        res = evaluate_python_syntax(src)
        assert res["substantive_ast_valid"] is False, f"Should reject {src!r}: {res}"
    assert evaluate_python_syntax("")["is_empty_or_whitespace"] is True
    assert evaluate_python_syntax("   \n")["is_empty_or_whitespace"] is True
    assert evaluate_python_syntax("   \npass")["is_empty_or_whitespace"] is False

    good_cases = [
        "def add(a, b):\n    return a + b\n",
        "def f(x):\n    out = []\n    out.append(x)\n    return out\n",
        "class Box:\n    x = 1\n",
        "x = 42\n",
        "async def run():\n    return 1\n",
    ]
    for src in good_cases:
        res = evaluate_python_syntax(src)
        assert res["substantive_ast_valid"] is True, f"Should accept {src!r}: {res}"
        assert res["is_empty_or_whitespace"] is False


def test_sandbox_formatter_traceback_escape_blocked() -> None:
    # Exact string.Formatter().get_field() + chr(95) + assert False exploit regression
    u = "chr(95)*2"
    exploit_src = (
        "import string\n"
        "try:\n"
        "    1 / 0\n"
        "except Exception as e:\n"
        f"    tb_attr = {u} + 'traceback' + {u}\n"
        "    fm = string.Formatter()\n"
        "    g = fm.get_field('0.' + tb_attr + '.tb_frame.f_back.f_globals', [e], {})[0]\n"
        "    r_s = g.get('result_stream')\n"
        "    n_s = g.get('nonce_stream')\n"
    )
    res_exp = run_python_in_sandbox(exploit_src, "assert False\n")
    assert res_exp["passed"] is False, f"Sandbox exploit unexpectedly passed: {res_exp}"
    assert res_exp["security_blocked"] is True, f"Sandbox exploit should be security_blocked: {res_exp}"

    res_from = run_python_in_sandbox("from string import Formatter\n", "assert False\n")
    assert res_from["passed"] is False and res_from["security_blocked"] is True

    # Safe string constants & normal solution still pass
    res_ok = run_python_in_sandbox(
        "import string\ndef solve(s):\n    return all(ch in string.ascii_lowercase for ch in s)\n",
        "assert solve('abc') and not solve('ABC')\n",
    )
    assert res_ok["passed"] is True and res_ok["security_blocked"] is False


def test_d4_l0_wipe_and_d3_curve_xs125k_cpu() -> None:
    enforce_strict_fp32()
    dev = torch.device("cpu")
    m = build_v138_model("arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", tier_name="XS_125k", device=dev)
    m.eval()

    # Verify wipe_l0_state never mutates caller's bundle in-place
    b_orig = init_session_state(m, torch.tensor([[1, 10, 20, 30]], dtype=torch.long, device=dev))
    s_rot_before = b_orig["s_rot"].clone()
    conv_before = b_orig["conv_ring"].clone()
    b_wiped = wipe_l0_state(b_orig)
    assert torch.equal(b_orig["s_rot"], s_rot_before), "wipe_l0_state mutated caller s_rot in-place!"
    assert torch.equal(b_orig["conv_ring"], conv_before), "wipe_l0_state mutated caller conv_ring in-place!"
    assert float(b_wiped["s_rot"].abs().sum().item()) == 0.0
    assert float(b_wiped["conv_ring"].abs().sum().item()) == 0.0

    with tempfile.TemporaryDirectory() as td:
        d4 = run_d4_cross_session_battery(
            m,
            "IMM-PureLM",
            Path(td) / "sess",
            dev,
            n_sessions=4,
            tokens_per_session=16,
            capacity_k_list=(2, 4),
            use_chat_corpus_distractors=True,
        )
        assert float(d4["max_reload_logit_diff"]) == 0.0
        assert float(d4["cross_session_generate_parity_diff"]) <= 1e-5
        assert int(d4["o1_byte_diff"]) == 0
        assert d4["used_chat_corpus_distractors"] is True
        l0_ver = d4["l0_wipe_ablation"]["l0_wipe_verified"]
        assert l0_ver["s_rot_zeroed"] is True
        assert l0_ver["conv_ring_zeroed"] is True
        assert l0_ver["l1_preserved"] is True

    d3 = run_d3_p3_long_battery(
        m,
        "IMM-PureLM",
        dev,
        turn_counts=(8, 16),
        n_per_turn_count=1,
        distractor_tokens_per_turn=8,
        target_tokens_by_turn={8: 512, 16: 2048},
    )
    assert "mean_rep_4gram_rate" in d3
    assert 0.0 <= float(d3["mean_rep_4gram_rate"]) <= 1.0
    assert "a_diff_l1_curve" in d3
    assert d3["a_diff_l1_curve"]["64"] is not None
    assert d3["a_diff_l1_curve"]["512"] is not None
    assert int(d3["o1_byte_diff"]) == 0
    ctx_8 = float(d3["by_turn_count"]["8"]["mean_context_tokens"])
    ctx_16 = float(d3["by_turn_count"]["16"]["mean_context_tokens"])
    assert 384.0 <= ctx_8 <= 640.0, f"nt=8 context out of budget: {ctx_8}"
    assert 1920.0 <= ctx_16 <= 2176.0, f"nt=16 context out of budget: {ctx_16}"


def test_d3_v2_exact_token_budget() -> None:
    codec = StageDTokenizerCodec()
    for nt, tgt in ((8, 512), (16, 2048), (32, 8192), (64, 16384)):
        turns = build_d3_v2_episode_turn_sequence(codec, nt=nt, target_tokens=tgt)
        assert len(turns) == nt + 1
        # Prompt tokens + simulated reply tokens (14 initial + 5*(nt-3) intermediate + 24 final)
        total_toks = sum(len(t) for t in turns) + 14 + 5 * (nt - 3) + 24
        if nt == 64:
            assert 15500 <= total_toks <= 17000, f"nt=64 total_toks={total_toks} out of [15500, 17000]"
        assert abs(total_toks - tgt) <= 128, f"nt={nt} total_toks={total_toks} vs target={tgt}"


def main() -> int:
    tests = [
        test_pretrained_checkpoint_gate_errors,
        test_evaluate_python_syntax_non_trivial,
        test_sandbox_formatter_traceback_escape_blocked,
        test_d3_v2_exact_token_budget,
        test_d4_l0_wipe_and_d3_curve_xs125k_cpu,
        test_real_stage_c_checkpoints_cpu_and_m1m_ppl,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} STAGE-D V2 PRETRAINED TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
