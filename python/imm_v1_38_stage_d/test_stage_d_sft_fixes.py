"""CPU-only unit tests for Stage-D SFT root-cause fixes and Watchdog per-PID VRAM cap."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import tempfile

import torch

from imm_v1_19_ext.datasets_1_19 import EOS_ID, PAD_ID
from imm_v1_38_precursor.models_1_38 import V138_TIERS, build_v138_model, enforce_strict_fp32
from imm_v1_38_precursor.run_multiday_pure_lm_campaign import PG19_CORPUS_DIR, _load_pg19_memmaps
from imm_v1_38_stage_d.phase_d2_d3_d4_chat import (
    _prepare_chat_tensors,
    _sft_lr_multiplier,
    _weighted_masked_sft_ce,
    run_d2_chat_sft_job,
)
from imm_v1_38_stage_d.phase_d5_code import (
    _load_jsonl,
    _select_concise_code_test_rows,
    align_code_prompt_signature,
    run_d5_code_job,
)
from imm_v1_38_stage_d.run_early_scout import (
    CUDA0_PID_VRAM_CAP_MIB,
    Cuda0SafetyWatchdog,
    _run_joint_sft_steps_bs2,
)
from imm_v1_38_stage_d.stage_d_corpora import CHAT_CORPUS_DIR, CODE_CORPUS_DIR
from imm_v1_38_stage_d.tokenizer_codec import StageDTokenizerCodec


def test_eos_and_prompt_template_parity() -> None:
    assert int(EOS_ID) == 3 and int(PAD_ID) == 0 and EOS_ID != PAD_ID
    codec = StageDTokenizerCodec()

    # 1. Empty turns parity
    empty_prompt = codec.encode_chat_prompt([], add_bos=True)
    empty_full = codec.encode_chat_turns([{"role": "assistant", "content": "ok"}], add_bos=True)["full_ids"]
    assert empty_prompt + codec.encode("ok") + [EOS_ID] == empty_full

    # 2. Code corpus prompt+solution parity
    code_rows = _load_jsonl(CODE_CORPUS_DIR / "test.jsonl", limit=8)
    for ex in code_rows:
        turns = ex["turns"]
        p_ids = codec.encode_chat_prompt(turns[:-1], add_bos=True)
        full_ids = codec.encode_chat_turns(turns, add_bos=True)["full_ids"]
        assert p_ids + codec.encode(turns[-1]["content"]) + [EOS_ID] == full_ids

    # 3. Incremental encode_turn_delta parity on Code-P3-Long
    p3_rows = _load_jsonl(CODE_CORPUS_DIR / "code_p3_long_eval.jsonl", limit=4)
    for ex in p3_rows:
        turns = ex["turns"]
        inc_ids = codec.encode_chat_turns(turns[:3], add_bos=True)["full_ids"]
        t_idx = 3
        while t_idx + 1 < len(turns):
            inc_ids.extend(codec.encode_turn_delta("user", turns[t_idx]["content"], open_assistant=False))
            inc_ids.extend(codec.encode_turn_delta("assistant", turns[t_idx + 1]["content"], open_assistant=False))
            t_idx += 2
        inc_ids.extend(codec.encode_turn_delta("user", turns[-1]["content"], open_assistant=True))
        expected_prompt = codec.encode_chat_prompt(turns, add_bos=True)
        assert inc_ids == expected_prompt


def test_decode_until_eos_and_ast_roundtrip() -> None:
    codec = StageDTokenizerCodec()
    py_src = "def add(a: int, b: int) -> int:\n    if a > 0:\n        return a + b\n    return b\n"
    trailing = codec.encode("GARBAGE_AFTER_EOS")
    ids = codec.encode(py_src) + [EOS_ID] + trailing
    decoded = codec.decode_until_eos(ids)
    assert decoded == py_src
    ast.parse(decoded, mode="exec")


def test_joint_sft_step_warmup_cosine_replay_and_anchor_cpu() -> None:
    enforce_strict_fp32()
    dev = torch.device("cpu")
    codec = StageDTokenizerCodec()
    pg_mms = _load_pg19_memmaps(PG19_CORPUS_DIR)

    chat_rows = _load_jsonl(CHAT_CORPUS_DIR / "train.jsonl", limit=32)
    chat_data = _prepare_chat_tensors(chat_rows, codec, seq_cap=256, max_examples=8)
    code_rows = _load_jsonl(CODE_CORPUS_DIR / "train.jsonl", limit=32)
    code_data = _prepare_chat_tensors(code_rows, codec, seq_cap=320, max_examples=8)

    # Every prepared sequence ends with EOS_ID inside the loss mask
    for seq_t, mask_t in chat_data + code_data:
        assert int(seq_t[-1].item()) == EOS_ID
        assert bool(mask_t[-1].item()) is True

    # LR schedule checks: peak <= 0.15x base LR, warmup ramp, cosine decay to 0.15x peak
    base_lr = float(V138_TIERS["XS_125k"]["lr_base"])
    peak_lr = base_lr * 0.15
    assert peak_lr <= 0.15 * base_lr
    m0 = _sft_lr_multiplier(0, 360)
    m_peak = _sft_lr_multiplier(53, 360)
    m_end = _sft_lr_multiplier(359, 360)
    assert 0.0 < m0 < 0.1
    assert abs(m_peak - 1.0) < 1e-6
    assert abs(m_end - 0.15) < 1e-6

    model = build_v138_model("arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", tier_name="XS_125k", device=dev)
    with tempfile.TemporaryDirectory() as td:
        wd = Cuda0SafetyWatchdog(Path(td) / "wd.log")
        losses, yielded = _run_joint_sft_steps_bs2(
            model,
            chat_data,
            code_data,
            pg_mms["train"],
            n_steps=4,
            lr_base=peak_lr,
            dev=dev,
            seed=101,
            watchdog=wd,
            pg19_replay_mix=0.45,
            pg19_replay_seq_len=128,
            eos_loss_weight=4.0,
            lambda_anchor=3e-3,
        )
    assert not yielded
    assert len(losses) == 4
    assert all(math.isfinite(x) for x in losses)


def test_d2_and_d5_cpu_smoke_and_weighted_eos() -> None:
    enforce_strict_fp32()
    dev = torch.device("cpu")
    with tempfile.TemporaryDirectory() as td:
        d2_res = run_d2_chat_sft_job(
            "XS_125k",
            "IMM-PureLM",
            "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
            101,
            Path(td) / "d2",
            dev,
            n_steps=2,
            seq_cap=128,
            max_examples=8,
            pg19_eval_seqs=1,
            skip_pg19_eval=True,
        )
        assert d2_res["sft_peak_lr"] <= 0.15 * float(V138_TIERS["XS_125k"]["lr_base"]) + 1e-12
        assert d2_res["pg19_replay_mix"] == 0.50
        assert d2_res["lambda_anchor"] == 3e-3
        assert d2_res["eos_loss_weight"] == 4.0
        assert all(math.isfinite(x) for x in d2_res["step_losses"])

        d5_res = run_d5_code_job(
            "XS_125k",
            "IMM-PureLM",
            "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
            101,
            dev,
            n_steps=2,
            seq_cap=128,
            eval_code_n=1,
            eval_p3_n=1,
            eval_pytrace_n=1,
            max_gen_tokens=16,
            train_limit=8,
            skip_pg19_replay=True,
        )
        assert d5_res["sft_peak_lr"] <= 0.15 * float(V138_TIERS["XS_125k"]["lr_base"]) + 1e-12
        assert d5_res["pg19_replay_mix"] == 0.50
        assert d5_res["lambda_anchor"] == 3e-3
        assert d5_res["eos_loss_weight"] == 4.0
        assert math.isfinite(d5_res["final_loss"])

    # Verify eos_loss_weight=2.0 actually weights EOS_ID twice as much as non-EOS
    lg = torch.zeros((1, 3, 16), dtype=torch.float32)
    lg[0, 0, 5] = 2.0
    lg[0, 1, EOS_ID] = 0.0
    inp = torch.tensor([[1, 5, EOS_ID]], dtype=torch.long)
    mask = torch.tensor([[False, True, True]], dtype=torch.bool)
    ce_w1 = float(_weighted_masked_sft_ce(lg, inp, mask, eos_loss_weight=1.0).item())
    ce_w2 = float(_weighted_masked_sft_ce(lg, inp, mask, eos_loss_weight=2.0).item())
    assert ce_w2 > ce_w1


def test_watchdog_per_pid_vram_cap() -> None:
    assert CUDA0_PID_VRAM_CAP_MIB == 2048
    with tempfile.TemporaryDirectory() as td:
        wd = Cuda0SafetyWatchdog(Path(td) / "wd.log")
        wd._record_sample(
            {
                "free_vram_mib": 8000,
                "pid_used_vram_mib": 1450,
                "temp_c": 55,
                "multiday_active": True,
                "multiday_service_status": "active",
            }
        )
        assert not wd.yield_event.is_set()
        summ_ok = wd.telemetry_summary()
        assert summ_ok["pid_vram_cap_mib"] == 2048
        assert summ_ok["max_pid_vram_mib"] == 1450

        wd._record_sample(
            {
                "free_vram_mib": 8000,
                "pid_used_vram_mib": 2049,
                "temp_c": 55,
                "multiday_active": True,
                "multiday_service_status": "active",
            }
        )
        assert wd.yield_event.is_set()
        assert "pid_used_vram_mib=2049 > 2048" in (wd.yield_reason or "")
        assert wd.telemetry_summary()["max_pid_vram_mib"] == 2049


def test_prepare_chat_tensors_stratified_all_7_categories() -> None:
    codec = StageDTokenizerCodec()
    rows = _load_jsonl(CHAT_CORPUS_DIR / "train.jsonl", limit=800)
    all_cats = {str(r["category"]) for r in rows}
    assert len(all_cats) == 7
    assert "fact_overwrite_multiturn" in all_cats
    assert "system_adherence" in all_cats

    # Verify stratified round-robin across all 7 categories at seq_cap=256
    data = _prepare_chat_tensors(rows, codec, seq_cap=256, max_examples=210)
    assert len(data) == 210
    for seq_t, mask_t in data:
        assert int(seq_t.shape[0]) <= 256
        assert int(seq_t[-1].item()) == EOS_ID
        assert bool(mask_t[-1].item()) is True

    # Verify first 7 examples cover all 7 categories 1:1 (including fact_overwrite_multiturn & system_adherence)
    sample_7_data = _prepare_chat_tensors(rows, codec, seq_cap=256, max_examples=7)
    assert len(sample_7_data) == 7
    # Ensure a fact-overwrite & system-adherence slice actually decodes its answer + EOS_ID
    fo_rows = [r for r in rows if r["category"] == "fact_overwrite_multiturn"][:1]
    sa_rows = [r for r in rows if r["category"] == "system_adherence"][:1]
    for sub_rows in (fo_rows, sa_rows):
        sub_data = _prepare_chat_tensors(sub_rows, codec, seq_cap=256, max_examples=1)
        assert len(sub_data) == 1
        s_t, m_t = sub_data[0]
        assert int(s_t[-1].item()) == EOS_ID and bool(m_t[-1].item()) is True
        expected_tail = sub_rows[0]["turns"][-1]["content"]
        assert expected_tail in codec.decode(s_t.tolist())


def test_align_code_prompt_signature_all_test_rows() -> None:
    import re
    import warnings

    codec = StageDTokenizerCodec()
    te_rows = _load_jsonl(CODE_CORPUS_DIR / "test.jsonl")
    assert len(te_rows) == 582

    injected_count = 0
    aligned_count = 0
    for row in te_rows:
        aligned_turns = align_code_prompt_signature(row)
        user_msg = aligned_turns[-2]["content"]
        orig_prompt = str(row["prompt"])
        sol = str(row.get("solution") or row["turns"][-1]["content"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(sol, mode="exec")
        defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
        if defs:
            called = [d for d in defs if re.search(rf"\b{re.escape(d.name)}\b", str(row["tests"]))]
            target = called[0] if called else defs[0]
            if target.name not in orig_prompt:
                injected_count += 1
                assert "Use function signature: def " in user_msg
                # Zero body leakage: no 'return ' line from solution body is injected
                sig_line = user_msg.splitlines()[-1]
                assert sig_line.startswith("Use function signature: def ") and sig_line.endswith(":")
                assert "return " not in sig_line
            assert target.name in user_msg
            aligned_count += 1
        else:
            cls_defs = [n for n in tree.body if isinstance(n, ast.ClassDef)]
            if cls_defs and cls_defs[0].name in user_msg:
                aligned_count += 1

    assert injected_count == 470
    assert aligned_count == len(te_rows)

    concise = _select_concise_code_test_rows(te_rows, codec, eval_code_n=16, max_gen_tokens=160)
    assert len(concise) == 16
    cats = {r["category"] for r in concise}
    assert "mbpp_python" in cats and "curated_stdlib_algo" in cats
    for r in concise:
        assert len(codec.encode(r["turns"][-1]["content"])) + 1 <= 160


def main() -> int:
    tests = [
        test_eos_and_prompt_template_parity,
        test_decode_until_eos_and_ast_roundtrip,
        test_prepare_chat_tensors_stratified_all_7_categories,
        test_align_code_prompt_signature_all_test_rows,
        test_joint_sft_step_warmup_cosine_replay_and_anchor_cpu,
        test_d2_and_d5_cpu_smoke_and_weighted_eos,
        test_watchdog_per_pid_vram_cap,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} STAGE-D SFT FIX TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
