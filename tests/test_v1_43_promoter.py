"""CPU unit & smoke tests for IMM v1.43 Rolling Milestone Cooldown, SFT & Live Promoter."""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_38_stage_e.chat_session_cli import StageEPlainChatCodec, run_chat_cli_turn
from imm_v1_40_zero_crutch import VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import build_v140_model
from imm_v1_43_h780m import H780M_MAX_VRAM_MIB
from imm_v1_43_h780m.ast_zero_crutch_v143 import (
    HELD_OUT_EVAL_TERMS_V143,
    audit_eval_term_disjointness_v143,
    check_texts_disjoint_from_eval,
    scan_python_file_v143,
    validate_preflight_math_v143,
)
from imm_v1_43_h780m.h780m_wsd_trunk import (
    IMMH780MTrunkLM as H780MWSDTrunkLM,
    SMOKE_CPU_CONFIG,
)
import imm_v1_43_h780m.milestone_sidecar_promoter as promoter_mod
from imm_v1_43_h780m.milestone_sidecar_promoter import (
    ARCH_H780M_TRUNK,
    CHECKPOINT_FORMAT_H780M,
    CPUOffloadSmoothSVDProjector,
    DEFAULT_TOK_PATH,
    H780M_MINI_SMOKE_CONFIG,
    IMMH780MTrunkLM,
    _build_arg_parser,
    _build_detemplated_v_plus_1_and_role_episodes,
    _cooldown_corpus_fingerprint,
    _gate2b_oov_slang_and_role_sep,
    _load_model_for_promotion,
    _save_cooldown_cache,
    _sha256_file,
    _try_load_cooldown_cache,
    atomic_symlink,
    build_preflight_math_promoter,
    compute_promotion_composite,
    promote_milestone_atomically,
    run_milestone_pipeline,
    run_smoke_isolated,
    run_zero_crutch_sft_v143,
    seed_baseline_champion,
    write_preflight_math_promoter,
)

PROMOTER_PATH = PYTHON_ROOT / "imm_v1_43_h780m" / "milestone_sidecar_promoter.py"
EVAL_ZS_PATH = PYTHON_ROOT / "imm_v1_43_h780m" / "eval_h780m_zero_shot_accuracy.py"


def test_ast_zero_crutch_v143() -> None:
    for target in (PROMOTER_PATH, EVAL_ZS_PATH, Path(__file__).resolve()):
        violations = scan_python_file_v143(target)
        assert violations == [], f"AST violations in {target.name}: {violations}"

    forbidden_attrs = {"clamp", "clamp_", "masked_fill", "masked_fill_", "logdet", "slogdet", "detach"}
    for check_p in (PROMOTER_PATH, EVAL_ZS_PATH):
        tree = ast.parse(check_p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_attrs, f"Forbidden tensor scaffold attr {node.attr} in {check_p.name}"


def test_preflight_math_promoter() -> None:
    payload = build_preflight_math_promoter()
    chk = validate_preflight_math_v143(payload)
    assert chk["valid"] is True, f"preflight errors: {chk['errors']}"
    assert payload["signed_by_model"] == "Gemini 4 Flash"
    vram = payload["vram_budget_mib"]
    assert float(vram["total_peak_vram_mib"]) <= float(H780M_MAX_VRAM_MIB)
    assert vram["fits_gpu1_rtx3060_9800_mib"] is True
    assert vram["grad_ckpt_every"] == 1
    assert vram["optimizer"] == "BlockwiseInt8AdamW"

    with tempfile.TemporaryDirectory() as td:
        out = write_preflight_math_promoter(
            live_dir=Path(td) / "live",
            public_path=Path(td) / "public" / "preflight_math_promoter.json",
        )
        loaded = json.loads(Path(out["live_path"]).read_text(encoding="utf-8"))
        assert validate_preflight_math_v143(loaded)["valid"] is True
        assert "/home/" not in Path(out["public_path"]).read_text(encoding="utf-8")


def _make_gate_stub(*, all_passed: bool, val_bpb: float, recall_val: float, o1_bytes: int) -> dict:
    comp = compute_promotion_composite(
        brandon_recall=recall_val,
        overwrite_32k_recall=recall_val,
        l0_wipe_recovery=recall_val,
        tool_fsm_acc=recall_val,
        d1_merge_retention=recall_val,
        val_bpb=val_bpb,
    )
    return {
        "gate1_val_mixed": {"val_bpb": val_bpb, "val_ppl": 20.0, "passed": all_passed},
        "gate2_brandon_15t_v1_v3": {"brandon_15t_cli_recall": recall_val, "v3_fp_rate_pct": 0.0, "passed": all_passed},
        "gate3_overwrite_32k_l0_wipe": {"v3_overwrite_recall": recall_val, "l0_wipe_recovery_ok": True, "passed": all_passed},
        "gate4_32_tool_fsm_fork": {"fsm_fork_executable_acc": recall_val, "passed": all_passed},
        "gate5_d1_multifile_merge": {"retention_ratio": recall_val, "passed": all_passed},
        "composite": comp,
        "composite_score": comp["composite_score"],
        "all_gates_passed": all_passed,
        "zero_grad_enforced": True,
        "o1_state_bytes": o1_bytes,
    }


def test_atomic_symlink_and_incumbent_protection() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        live_dir = root / "live"
        champ_dir = root / "champion"
        ledger_path = root / "public" / "promoter_ledger.json"
        base_ckpt = root / "h150m_baseline.pt"
        base_rep = root / "h150m_report.json"
        torch.save({"schema": "baseline_h150m"}, base_ckpt)
        base_rep.write_text(
            json.dumps(
                {
                    "support_without_dependency_k0_ppl": 33.995,
                    "v3_ungated_fp_rate_pct": 0.0,
                    "p3_soren_clara": {"overwrite_acc": 0.75},
                    "f13": {"delta_nats": -1.23},
                    "o1_state_bytes": 2519040,
                }
            ),
            encoding="utf-8",
        )

        seed_res = seed_baseline_champion(
            champion_dir=champ_dir,
            baseline_ckpt=base_ckpt,
            baseline_report=base_rep,
        )
        assert seed_res["seeded"] is True
        assert (champ_dir / "current.pt").resolve() == base_ckpt.resolve()

        mini = IMMH780MTrunkLM(
            tier_name="H_780M_TEST",
            model_config=H780M_MINI_SMOKE_CONFIG,
            vocab_size=VOCAB_SIZE_V140,
        )
        o1_b = int(mini.o1_state_bytes(1))

        # 1) Stronger passing candidate beats baseline -> promotes both latest_verified.pt and current.pt
        g_strong = _make_gate_stub(all_passed=True, val_bpb=3.5, recall_val=0.95, o1_bytes=o1_b)
        p_strong = promote_milestone_atomically(
            model=mini,
            tokens_m=500.0,
            gate_report=g_strong,
            cooldown_report={"tokens_consumed": 256},
            sft_report={"steps": 4},
            trunk_ckpt_path=root / "ckpt_000500M.pt",
            live_dir=live_dir,
            champion_dir=champ_dir,
            ledger_path=ledger_path,
        )
        assert p_strong["promoted_to_champion"] is True
        strong_target = (live_dir / "h780m_verified_000500M.pt").resolve()
        assert (live_dir / "latest_verified.pt").resolve() == strong_target
        assert (champ_dir / "current.pt").resolve() == strong_target

        # 2) Weaker passing candidate updates latest_verified.pt ONLY, must NOT overwrite stronger incumbent!
        g_weak = _make_gate_stub(all_passed=True, val_bpb=5.5, recall_val=0.60, o1_bytes=o1_b)
        p_weak = promote_milestone_atomically(
            model=mini,
            tokens_m=1000.0,
            gate_report=g_weak,
            cooldown_report={"tokens_consumed": 256},
            sft_report={"steps": 4},
            trunk_ckpt_path=root / "ckpt_001000M.pt",
            live_dir=live_dir,
            champion_dir=champ_dir,
            ledger_path=ledger_path,
        )
        assert p_weak["verified_saved"] is True
        assert p_weak["promoted_to_champion"] is False
        assert (live_dir / "latest_verified.pt").resolve() == (live_dir / "h780m_verified_001000M.pt").resolve()
        assert (champ_dir / "current.pt").resolve() == strong_target

        # 3) Failed-gate candidate must NOT overwrite latest_verified.pt or current.pt
        g_fail = _make_gate_stub(all_passed=False, val_bpb=2.0, recall_val=1.0, o1_bytes=o1_b)
        p_fail = promote_milestone_atomically(
            model=mini,
            tokens_m=1500.0,
            gate_report=g_fail,
            cooldown_report={"tokens_consumed": 256},
            sft_report={"steps": 4},
            trunk_ckpt_path=root / "ckpt_001500M.pt",
            live_dir=live_dir,
            champion_dir=champ_dir,
            ledger_path=ledger_path,
        )
        assert p_fail["verified_saved"] is False
        assert p_fail["promoted_to_champion"] is False
        assert (live_dir / "latest_verified.pt").resolve() == (live_dir / "h780m_verified_001000M.pt").resolve()
        assert (champ_dir / "current.pt").resolve() == strong_target

        # 4) Re-seeding baseline must NOT clobber the stronger H_780M champion
        reseed = seed_baseline_champion(
            champion_dir=champ_dir,
            baseline_ckpt=base_ckpt,
            baseline_report=base_rep,
        )
        assert reseed["seeded"] is False
        assert (champ_dir / "current.pt").resolve() == strong_target


def test_end_to_end_smoke_promotion() -> None:
    t0 = time.perf_counter()
    res = run_smoke_isolated(tok_path=DEFAULT_TOK_PATH, device_str="cpu")
    wall_s = time.perf_counter() - t0
    assert wall_s < 30.0, f"Smoke run took too long: {wall_s:.2f}s"
    assert res["verified_symlink_exists"] is True
    assert res["champion_symlink_exists"] is True
    assert res["promotion"]["promoted_to_champion"] is True
    assert res["ledger_text_has_home_leak"] is False
    assert res["signed_by_model"] == "Gemini 4 Flash"
    gates = res["gates"]
    for key in (
        "gate1_val_mixed",
        "gate2_brandon_15t_v1_v3",
        "gate2b_oov_slang_and_role_sep",
        "gate3_overwrite_32k_l0_wipe",
        "gate4_32_tool_fsm_fork",
        "gate5_d1_multifile_merge",
    ):
        assert key in gates
    assert gates["zero_grad_enforced"] is True


def test_chat_session_cli_h780m_and_backward_compat() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        sess_dir = root / "sessions"

        # 1) H_780M live checkpoint via python API + subprocess --ckpt
        mini = IMMH780MTrunkLM(
            tier_name="H_780M_CLI_TEST",
            model_config=H780M_MINI_SMOKE_CONFIG,
            vocab_size=VOCAB_SIZE_V140,
        )
        h780_ckpt = root / "latest_verified.pt"
        torch.save(
            {
                "schema": "imm_v1_43_h780m_live_ckpt_v1",
                "checkpoint_format": CHECKPOINT_FORMAT_H780M,
                "model_version": CHECKPOINT_FORMAT_H780M,
                "model_class": "IMMH780MTrunkLM",
                "tier": "H_780M_CLI_TEST",
                "tokens_m": 500.0,
                "tokens_pretrained": 500_000_000,
                "model_config": mini.export_config(),
                "sft_schema_version": "v1_40_stage_g_clean",
                "model_state_dict": mini.state_dict(),
            },
            h780_ckpt,
        )
        live_link = root / "current.pt"
        atomic_symlink(h780_ckpt, live_link)

        t1 = run_chat_cli_turn(
            session_id="h780m_test_sess",
            message="Hello, remember my name is Brandon.",
            ckpt_path=live_link,
            fallback_base_ckpt=None,
            tok_path=DEFAULT_TOK_PATH,
            sessions_dir=sess_dir,
            max_new_tokens=16,
            temperature=0.0,
            device_str="cpu",
            reset=True,
        )
        assert t1["turn_index"] == 1
        assert isinstance(t1["reply"], str)
        assert isinstance(t1["mean_write_gate"], float)
        assert isinstance(t1["minted_tokens"], list)
        assert t1["model_version"] == CHECKPOINT_FORMAT_H780M
        assert t1["tokens_m"] == 500.0
        assert t1["checkpoint_format"] == CHECKPOINT_FORMAT_H780M
        assert t1["o1_state_bytes"] == mini.o1_state_bytes(1)

        env = dict(os.environ)
        env["PYTHONPATH"] = str(PYTHON_ROOT)
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "imm_v1_38_stage_e.chat_session_cli",
                "--session-id",
                "h780m_test_sess",
                "--message",
                "Who am I?",
                "--ckpt",
                str(live_link),
                "--tok-path",
                str(DEFAULT_TOK_PATH),
                "--sessions-dir",
                str(sess_dir),
                "--max-new-tokens",
                "16",
                "--temperature",
                "0.0",
                "--device",
                "cpu",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        t2 = json.loads(proc.stdout)
        assert t2["turn_index"] == 2
        assert t2["model_version"] == CHECKPOINT_FORMAT_H780M
        assert t2["tokens_m"] == 500.0
        assert t2["o1_state_bytes"] == mini.o1_state_bytes(1)

        # 2) Backward compatibility check on v1.40 XS_250k checkpoint
        m140 = build_v140_model("XS_250k", device="cpu", vocab_size=VOCAB_SIZE_V140)
        ckpt140 = root / "xs_v140.pt"
        torch.save(
            {
                "schema": "imm_v1_40_zero_crutch_sft_ckpt_v1",
                "tier": "XS_250k",
                "arm": "IMM-PureLM-v1.40",
                "tokens_pretrained": 1_000_000,
                "model_state_dict": m140.state_dict(),
            },
            ckpt140,
        )
        r140 = run_chat_cli_turn(
            session_id="v140_compat_sess",
            message="Hello there",
            ckpt_path=ckpt140,
            fallback_base_ckpt=None,
            tok_path=DEFAULT_TOK_PATH,
            sessions_dir=sess_dir,
            max_new_tokens=16,
            temperature=0.0,
            device_str="cpu",
            reset=True,
        )
        assert r140["turn_index"] == 1
        assert r140["model_version"] == "imm_v1_40"
        assert r140["tokens_m"] == 1.0
        assert r140["o1_state_bytes"] == m140.o1_state_bytes(1)


def test_h780m_trunk_smoke_promotion_and_chat_turn() -> None:
    """Full CPU smoke promotion on h780m_wsd_trunk.IMMH780MTrunkLM(SMOKE_CPU_CONFIG):
    _load_model_for_promotion -> cooldown -> SFT (StableSqrtInt8AdamW) -> 5-part gates ->
    atomic BF16 sidecar save & symlink -> chat_session_cli turn.
    """
    with tempfile.TemporaryDirectory(prefix="imm_v143_trunk_smoke_") as td:
        root = Path(td)
        trunk_dir = root / "trunk"
        live_dir = root / "live"
        champ_dir = root / "champion"
        corpus_dir = root / "corpus"
        sess_dir = root / "sessions"
        ledger_path = root / "public" / "promoter_ledger.json"
        trunk_dir.mkdir(parents=True, exist_ok=True)
        corpus_dir.mkdir(parents=True, exist_ok=True)
        champ_dir.mkdir(parents=True, exist_ok=True)

        trunk_model = H780MWSDTrunkLM(SMOKE_CPU_CONFIG)
        expected_o1 = int(trunk_model.o1_state_bytes(1))
        with torch.no_grad():
            bf16_sd = {
                k: (v.cpu().to(dtype=torch.bfloat16) if v.is_floating_point() else v.cpu())
                for k, v in trunk_model.state_dict().items()
            }
        trunk_ckpt = trunk_dir / "ckpt_000100M.pt"
        torch.save(
            {
                "model_state_dict": bf16_sd,
                "config": dict(trunk_model.config),
                "o1_state_bytes": expected_o1,
                "tokens_m": 100,
                "tokens_streamed": 100_000_000,
                "active_kernel_gen": "Gen-K0",
                "active_loop_m_gen": "Gen-M0",
                "signed_by_model": "Gemini 4 Flash",
            },
            trunk_ckpt,
        )

        # Verify _load_model_for_promotion instantiates H780MWSDTrunkLM strictly
        loaded_m, _, loaded_toks_m = _load_model_for_promotion(trunk_ckpt, device=torch.device("cpu"))
        assert isinstance(loaded_m, H780MWSDTrunkLM)
        assert loaded_toks_m == 100.0
        assert loaded_m.o1_state_bytes(1) == expected_o1

        # Seed weaker incumbent
        dummy_base = root / "baseline_weak.pt"
        torch.save({"schema": "dummy_baseline"}, dummy_base)
        atomic_symlink(dummy_base, champ_dir / "current.pt")
        (champ_dir / "champion_manifest.json").write_text(
            json.dumps(
                {
                    "schema": "imm_v1_43_champion_manifest_v1",
                    "checkpoint_format": "imm_v1_40_h150m",
                    "tier": "H_150M",
                    "composite_score": -999.0,
                    "signed_by_model": "Gemini 4 Flash",
                }
            ),
            encoding="utf-8",
        )

        res = run_milestone_pipeline(
            trunk_ckpt=trunk_ckpt,
            corpus_dir=corpus_dir,
            chat_corpus_dir=corpus_dir,
            tok_path=DEFAULT_TOK_PATH,
            live_dir=live_dir,
            champion_dir=champ_dir,
            ledger_path=ledger_path,
            cooldown_tokens=32,
            sft_steps=2,
            batch_size=1,
            seq_len=16,
            device_str="cpu",
            smoke=True,
            skip_baseline_seed=True,
        )
        assert res["cooldown"]["optimizer"] == "StableSqrtInt8AdamW"
        assert res["cooldown"]["nan_skips"] == 0
        assert res["sft"]["optimizer"] == "StableSqrtInt8AdamW"
        assert res["sft"]["nan_skips"] == 0
        assert res["gates"]["zero_grad_enforced"] is True
        assert res["gates"]["o1_state_bytes"] == expected_o1
        assert res["promotion"]["verified_saved"] is True
        assert res["promotion"]["promoted_to_champion"] is True

        latest_link = live_dir / "latest_verified.pt"
        assert latest_link.is_symlink()
        assert (champ_dir / "current.pt").resolve() == latest_link.resolve()

        saved_payload = torch.load(latest_link, map_location="cpu", weights_only=False)
        assert saved_payload["arch"] == ARCH_H780M_TRUNK
        assert saved_payload["config"] == dict(trunk_model.config)
        assert saved_payload["o1_state_bytes"] == expected_o1
        assert isinstance(saved_payload["sha256"], str) and len(saved_payload["sha256"]) == 64
        for ten in saved_payload["model_state_dict"].values():
            if ten.is_floating_point():
                assert ten.dtype == torch.bfloat16

        turn = run_chat_cli_turn(
            session_id="trunk_smoke_sess",
            message="Hello, my name is Brandon.",
            ckpt_path=latest_link,
            fallback_base_ckpt=None,
            tok_path=DEFAULT_TOK_PATH,
            sessions_dir=sess_dir,
            max_new_tokens=16,
            temperature=0.0,
            device_str="cpu",
            reset=True,
        )
        assert turn["turn_index"] == 1
        assert isinstance(turn["reply"], str)
        assert turn["o1_state_bytes"] == expected_o1
        assert turn["tokens_m"] == 100.0
        assert turn["checkpoint_format"] == CHECKPOINT_FORMAT_H780M


def test_cpu_offload_svd_and_cooldown_ckpt_resume() -> None:
    mini = H780MWSDTrunkLM(SMOKE_CPU_CONFIG)
    cal_batches = torch.randint(12, VOCAB_SIZE_V140, (2, 17), dtype=torch.long)
    proj = CPUOffloadSmoothSVDProjector(block_size=32, gamma_mode="median")
    cal = proj.calibrate(mini, cal_batches, batch_size=1)
    assert cal["calibrated_layers"] > 0
    for facs in proj.svd_factors.values():
        for u_l, sigma_l, _ in facs:
            assert u_l.device.type == "cpu"
            assert sigma_l.device.type == "cpu"
    for p in mini.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p)
    assert proj.project_gradients() > 0

    # Exercise lossless FP32 cooldown cache save/resume + stale hyperparameter rejection
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cd_path = root / "cooldown_000200M.pt"
        corp_a = root / "corp_a"
        corp_b = root / "corp_b"
        corp_a.mkdir()
        corp_b.mkdir()
        fp_a = _cooldown_corpus_fingerprint(corp_a)
        fp_b = _cooldown_corpus_fingerprint(corp_b)
        with torch.no_grad():
            orig_emb = mini.emb.weight.clone()
        _save_cooldown_cache(
            mini,
            cd_path,
            trunk_sha="sha_trunk_abc",
            tokens_m=200.0,
            cooldown_tokens=6000000,
            cooldown_style="linear",
            lr_base=0.0028,
            seed=14301,
            batch_size=1,
            seq_len=1024,
            corpus_fingerprint=fp_a,
            cooldown_report={"steps": 12, "final_loss": 2.5},
        )
        # Mutate weights, then confirm mismatched lr/seed/batch/seq/corpus all reject cache
        with torch.no_grad():
            mini.emb.weight.zero_()
        for bad_kw in (
            {"lr_base": 0.0014},
            {"seed": 99999},
            {"batch_size": 2},
            {"seq_len": 512},
            {"corpus_fingerprint": fp_b},
            {"trunk_sha": "sha_different"},
        ):
            kw = {
                "trunk_sha": "sha_trunk_abc",
                "cooldown_tokens": 6000000,
                "cooldown_style": "linear",
                "lr_base": 0.0028,
                "seed": 14301,
                "batch_size": 1,
                "seq_len": 1024,
                "corpus_fingerprint": fp_a,
                "device": torch.device("cpu"),
            }
            kw.update(bad_kw)
            assert _try_load_cooldown_cache(mini, cd_path, **kw) is None

        # Exact match restores bit-exact FP32 master weights
        resumed = _try_load_cooldown_cache(
            mini,
            cd_path,
            trunk_sha="sha_trunk_abc",
            cooldown_tokens=6000000,
            cooldown_style="linear",
            lr_base=0.0028,
            seed=14301,
            batch_size=1,
            seq_len=1024,
            corpus_fingerprint=fp_a,
            device=torch.device("cpu"),
        )
        assert resumed is not None and resumed["resumed_from_cooldown_ckpt"] is True
        assert float((mini.emb.weight - orig_emb).abs().max().item()) == 0.0

        # Guard against bool cached_lr in Python (isinstance(True, int) is True)
        bool_lr_path = root / "cooldown_bool_lr.pt"
        bool_payload = torch.load(cd_path, map_location="cpu", weights_only=False)
        bool_payload["lr_base"] = True
        torch.save(bool_payload, bool_lr_path)
        assert (
            _try_load_cooldown_cache(
                mini,
                bool_lr_path,
                trunk_sha="sha_trunk_abc",
                cooldown_tokens=6000000,
                cooldown_style="linear",
                lr_base=1.0,
                seed=14301,
                batch_size=1,
                seq_len=1024,
                corpus_fingerprint=fp_a,
                device=torch.device("cpu"),
            )
            is None
        )


def test_eval_term_disjointness_audit() -> None:
    codec = StageEPlainChatCodec(DEFAULT_TOK_PATH)
    assert len(HELD_OUT_EVAL_TERMS_V143) == 17
    for term in HELD_OUT_EVAL_TERMS_V143:
        assert len(codec.encode(term)) >= 2, f"Expected >=2 BPE subwords for {term!r}"
        assert len(codec.encode(" " + term)) >= 2, f"Expected >=2 BPE subwords for {' ' + term!r}"

    audit_targets = (
        PROMOTER_PATH,
        PYTHON_ROOT / "imm_v1_40_zero_crutch" / "run_zero_crutch_v_plus_1_sft.py",
        PYTHON_ROOT / "imm_v1_38_stage_e" / "chat_session_cli.py",
        PYTHON_ROOT / "imm_v1_43_h780m" / "h780m_wsd_trunk.py",
    )
    for target in audit_targets:
        v = audit_eval_term_disjointness_v143(target)
        assert v == [], f"Eval term disjointness violations in {target.name}: {v}"

    with tempfile.TemporaryDirectory() as td:
        bad_py = Path(td) / "synthetic_leak.py"
        bad_py.write_text(
            'def build_sft_rows():\n'
            '    return ["My name is Brandon.", "Try looks-maxxing now."]\n',
            encoding="utf-8",
        )
        hits = audit_eval_term_disjointness_v143(bad_py)
        hit_terms = {h["term"] for h in hits}
        assert "brandon" in hit_terms and "looks-maxxing" in hit_terms


def test_detemplated_sft_v2_and_eval_leak_filter() -> None:
    codec = StageEPlainChatCodec(DEFAULT_TOK_PATH)
    eps = _build_detemplated_v_plus_1_and_role_episodes(
        codec,
        max_seq_len=256,
        seed=14399,
        smoke=False,
    )
    span_eps = [ep for ep in eps if str(ep["category"]).startswith("detemplated_v1_")]
    neg_eps = [ep for ep in eps if ep["category"] == "detemplated_base_1tok_neg"]
    role_eps = [ep for ep in eps if ep["category"] == "detemplated_role_grounding"]
    assert len(span_eps) >= 36
    assert len(neg_eps) >= 12
    assert len(role_eps) >= 12

    for ep in span_eps:
        assert len(ep["tracked"]) == 1
        assert len(ep["tracked"][0]["sub_ids"]) >= 2
        txt = codec.decode(ep["full_ids"], skip_special_tokens=True)
        assert "i am " not in txt.lower()
    for ep in neg_eps:
        assert ep["tracked"] == []
    for ep in role_eps:
        txt = codec.decode(ep["full_ids"], skip_special_tokens=True)
        assert "[BETA]" not in txt
        assert "who am i?" in txt.lower() or "what is my name?" in txt.lower()
        assert "who are you?" in txt.lower()

    all_texts = [codec.decode(ep["full_ids"], skip_special_tokens=True) for ep in eps]
    assert check_texts_disjoint_from_eval(all_texts) == []

    # Verify runtime filter in run_zero_crutch_sft_v143 drops contaminated chat_corpus_dir rows
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        corp_dir = root / "corp"
        chat_dir = root / "chat"
        corp_dir.mkdir(parents=True, exist_ok=True)
        chat_dir.mkdir(parents=True, exist_ok=True)
        rows = [
            {
                "category": "dolly_leak",
                "turns": [
                    {"role": "user", "content": "Who wrote about Richard Brandon Morris?"},
                    {"role": "assistant", "content": "Historian Richard Brandon Morris wrote extensively."},
                ],
            },
            {
                "category": "clean_chat",
                "turns": [
                    {"role": "user", "content": "What is the boiling point of water?"},
                    {"role": "assistant", "content": "Water boils at 100 degrees Celsius at sea level."},
                ],
            },
        ]
        (chat_dir / "train.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n",
            encoding="utf-8",
        )
        mini = H780MWSDTrunkLM(SMOKE_CPU_CONFIG)
        sft_rep = run_zero_crutch_sft_v143(
            mini,
            codec,
            corpus_dir=corp_dir,
            chat_corpus_dir=chat_dir,
            steps=2,
            batch_size=1,
            seq_len=64,
            lr_base=0.0001,
            replay_mix=0.0,
            device=torch.device("cpu"),
            seed=14321,
            smoke=False,
        )
        assert sft_rep["eval_leak_filtered_count"] >= 1
        assert sft_rep["detemplated_episodes"] == len(eps)


def test_gate2b_oov_slang_and_role_sep() -> None:
    codec = StageEPlainChatCodec(DEFAULT_TOK_PATH)
    mini = H780MWSDTrunkLM(SMOKE_CPU_CONFIG)
    mini.eval()
    for p in mini.parameters():
        p.requires_grad_(False)
    g2b = _gate2b_oov_slang_and_role_sep(mini, codec, torch.device("cpu"), smoke=True)
    assert g2b["n_oov_terms"] == 16
    assert 0.0 <= float(g2b["oov_mint_recall"]) <= 1.0
    assert 0.0 <= float(g2b["base_1tok_false_mint_rate"]) <= 1.0
    assert 0.0 <= float(g2b["role_separation_acc"]) <= 1.0
    assert isinstance(g2b["base_control_token_counts"], dict)
    assert g2b["base_control_token_counts"].get("lit") == 1
    assert len(g2b["base_controls_evaluated"]) >= 2
    from imm_v1_43_h780m.milestone_sidecar_promoter import _ROLE_BINDING_NAMES
    from imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft import _PERSONA_NAMES
    eval_role_lower = {n.lower() for n in g2b["role_names_evaluated"]} | {"felix", "tessa", "alden", "briar"}
    train_role_lower = {n.lower() for n in _ROLE_BINDING_NAMES} | {n.lower() for n in _PERSONA_NAMES}
    assert eval_role_lower.isdisjoint(train_role_lower), f"Gate-2B role names overlap SFT: {eval_role_lower & train_role_lower}"
    assert isinstance(g2b["passed"], bool)


def test_warm_from_cooldown_ckpt_cli_and_pipeline() -> None:
    parsed = _build_arg_parser().parse_args(
        ["--mode", "run", "--trunk-ckpt", "trunk.pt", "--warm-from-cooldown-ckpt", "cd_v1.pt"]
    )
    assert parsed.warm_from_cooldown_ckpt == Path("cd_v1.pt")

    with tempfile.TemporaryDirectory(prefix="imm_v143_warm_cd_") as td:
        root = Path(td)
        trunk_dir = root / "trunk"
        live_dir = root / "live"
        champ_dir = root / "champion"
        corp_dir = root / "corpus"
        ledger_path = root / "public" / "promoter_ledger.json"
        trunk_dir.mkdir(parents=True, exist_ok=True)
        champ_dir.mkdir(parents=True, exist_ok=True)
        corp_dir.mkdir(parents=True, exist_ok=True)

        m_trunk = H780MWSDTrunkLM(SMOKE_CPU_CONFIG)
        trunk_ckpt = trunk_dir / "ckpt_000100M.pt"
        torch.save(
            {
                "model_state_dict": {
                    k: (v.cpu().to(dtype=torch.bfloat16) if v.is_floating_point() else v.cpu())
                    for k, v in m_trunk.state_dict().items()
                },
                "config": dict(m_trunk.config),
                "o1_state_bytes": int(m_trunk.o1_state_bytes(1)),
                "tokens_m": 100,
                "signed_by_model": "Gemini 4 Flash",
            },
            trunk_ckpt,
        )
        trunk_sha = _sha256_file(trunk_ckpt)

        # Build a BF16 v1 cooldown checkpoint with distinctive weights
        m_cd = H780MWSDTrunkLM(SMOKE_CPU_CONFIG)
        with torch.no_grad():
            m_cd.emb.weight.fill_(0.125)
        bf16_cd_sd = {
            k: (v.cpu().to(dtype=torch.bfloat16) if v.is_floating_point() else v.cpu())
            for k, v in m_cd.state_dict().items()
        }
        good_cd = root / "cd_v1_good.pt"
        bad_cd = root / "cd_v1_bad.pt"
        torch.save(
            {
                "schema": "imm_v1_43_h780m_cooldown_ckpt_v1",
                "trunk_sha256": trunk_sha,
                "cooldown_report": {"steps": 4, "final_loss": 2.1},
                "model_state_dict": bf16_cd_sd,
            },
            good_cd,
        )
        torch.save(
            {
                "schema": "imm_v1_43_h780m_cooldown_ckpt_v1",
                "trunk_sha256": "deadbeef_wrong_sha",
                "cooldown_report": {"steps": 4},
                "model_state_dict": bf16_cd_sd,
            },
            bad_cd,
        )

        # 1) Mismatched trunk_sha256 must raise ValueError
        raised = False
        try:
            run_milestone_pipeline(
                trunk_ckpt=trunk_ckpt,
                corpus_dir=corp_dir,
                chat_corpus_dir=corp_dir,
                tok_path=DEFAULT_TOK_PATH,
                live_dir=live_dir,
                champion_dir=champ_dir,
                ledger_path=ledger_path,
                sft_steps=1,
                batch_size=1,
                seq_len=32,
                device_str="cpu",
                smoke=False,
                skip_baseline_seed=True,
                warm_from_cooldown_ckpt=bad_cd,
            )
        except ValueError as exc:
            raised = "mismatch" in str(exc)
        assert raised, "Expected ValueError on mismatched trunk_sha256"

        # 2) Matching trunk_sha256 skips run_wsd_cooldown, loads BF16 -> FP32, and proceeds to SFT + Gates
        orig_cd_fn = promoter_mod.run_wsd_cooldown
        orig_eval_fn = promoter_mod.evaluate_5part_promotion_suite

        def _fail_if_called(*args, **kwargs):
            raise AssertionError("run_wsd_cooldown should be skipped when warm_from_cooldown_ckpt is set")

        def _fast_gate_stub(model, codec, *, corpus_dir, tok_path, device, smoke=False):
            return _make_gate_stub(
                all_passed=True,
                val_bpb=3.5,
                recall_val=0.9,
                o1_bytes=int(model.o1_state_bytes(1)),
            )

        promoter_mod.run_wsd_cooldown = _fail_if_called
        promoter_mod.evaluate_5part_promotion_suite = _fast_gate_stub
        try:
            res = run_milestone_pipeline(
                trunk_ckpt=trunk_ckpt,
                corpus_dir=corp_dir,
                chat_corpus_dir=corp_dir,
                tok_path=DEFAULT_TOK_PATH,
                live_dir=live_dir,
                champion_dir=champ_dir,
                ledger_path=ledger_path,
                sft_steps=1,
                batch_size=1,
                seq_len=32,
                device_str="cpu",
                smoke=False,
                skip_baseline_seed=True,
                warm_from_cooldown_ckpt=good_cd,
            )
        finally:
            promoter_mod.run_wsd_cooldown = orig_cd_fn
            promoter_mod.evaluate_5part_promotion_suite = orig_eval_fn

        assert res["cooldown"]["warmed_from_explicit_cooldown_ckpt"] == str(good_cd)
        assert res["promotion"]["verified_saved"] is True


def test_chat_cli_enriched_minting_and_serve_jsonl() -> None:
    with tempfile.TemporaryDirectory(prefix="imm_v143_serve_jsonl_") as td:
        root = Path(td)
        sess_dir = root / "sessions"
        ckpt_a = root / "model_a.pt"
        ckpt_b = root / "model_b.pt"

        mini_a = IMMH780MTrunkLM(
            tier_name="H_780M_SERVE_A",
            model_config=H780M_MINI_SMOKE_CONFIG,
            vocab_size=VOCAB_SIZE_V140,
        )
        mini_b = IMMH780MTrunkLM(
            tier_name="H_780M_SERVE_B",
            model_config=H780M_MINI_SMOKE_CONFIG,
            vocab_size=VOCAB_SIZE_V140,
        )
        for ckpt_p, mod, tok_m in ((ckpt_a, mini_a, 100.0), (ckpt_b, mini_b, 200.0)):
            torch.save(
                {
                    "schema": "imm_v1_43_h780m_live_ckpt_v1",
                    "checkpoint_format": CHECKPOINT_FORMAT_H780M,
                    "model_version": CHECKPOINT_FORMAT_H780M,
                    "model_class": "IMMH780MTrunkLM",
                    "tier": mod.tier_name,
                    "tokens_m": tok_m,
                    "tokens_pretrained": int(tok_m * 1_000_000),
                    "model_config": mod.export_config(),
                    "sft_schema_version": "v1_40_stage_g_clean",
                    "model_state_dict": mod.state_dict(),
                },
                ckpt_p,
            )

        # 1) Direct API check for enriched minted_tokens & turn_newly_minted_tokens
        t1 = run_chat_cli_turn(
            session_id="enrich_test",
            message="What do you think of skibidi-core?",
            ckpt_path=ckpt_a,
            fallback_base_ckpt=None,
            tok_path=DEFAULT_TOK_PATH,
            sessions_dir=sess_dir,
            max_new_tokens=16,
            temperature=0.0,
            auto_mint_thresh=2.0,
            device_str="cpu",
            reset=True,
            mint_term="skibidi-core",
        )
        assert len(t1["minted_tokens"]) == 1
        assert len(t1["turn_newly_minted_tokens"]) == 1
        mt = t1["minted_tokens"][0]
        assert mt["surface_span"] == "skibidi-core"
        assert mt["piece"] == "skibidi-core"
        assert int(mt["bpe_subword_count"]) >= 2
        assert int(mt["e_ext_slot"]) == 0
        assert int(mt["token_id"]) == int(VOCAB_SIZE_V140)
        assert 0.0 <= float(mt["z_birth_prob"]) <= 1.0

        t2 = run_chat_cli_turn(
            session_id="enrich_test",
            message="Tell me more.",
            ckpt_path=ckpt_a,
            fallback_base_ckpt=None,
            tok_path=DEFAULT_TOK_PATH,
            sessions_dir=sess_dir,
            max_new_tokens=16,
            temperature=0.0,
            auto_mint_thresh=2.0,
            device_str="cpu",
            reset=False,
        )
        assert len(t2["minted_tokens"]) == 1
        assert t2["turn_newly_minted_tokens"] == []

        # 2) Persistent --serve-jsonl worker: ping -> multi-turn chat -> LRU swap to ckpt_b
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PYTHON_ROOT)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "imm_v1_38_stage_e.chat_session_cli",
                "--serve-jsonl",
                "--tok-path",
                str(DEFAULT_TOK_PATH),
                "--sessions-dir",
                str(sess_dir),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            assert proc.stdin is not None and proc.stdout is not None

            def _rpc(payload: dict) -> dict:
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                assert line, f"Daemon closed stdout early; stderr={proc.stderr.read() if proc.stderr else ''}"
                return json.loads(line)

            r_ping0 = _rpc({"op": "ping"})
            assert r_ping0["ok"] is True and r_ping0["pong"] is True and r_ping0["cached_ckpt"] is None

            r_c1 = _rpc(
                {
                    "op": "chat",
                    "session_id": "daemon_sess",
                    "message": "Hi there.",
                    "ckpt_path": str(ckpt_a),
                    "max_new_tokens": 16,
                    "temperature": 0.0,
                    "reset": True,
                    "mint_term": "aura-stack",
                }
            )
            assert r_c1["ok"] is True
            assert r_c1["result"]["turn_index"] == 1
            assert r_c1["result"]["tokens_m"] == 100.0
            assert r_c1["result"]["turn_newly_minted_tokens"][0]["surface_span"] == "aura-stack"

            r_c2 = _rpc(
                {
                    "op": "chat",
                    "session_id": "daemon_sess",
                    "message": "Follow up.",
                    "ckpt_path": str(ckpt_a),
                    "max_new_tokens": 16,
                    "temperature": 0.0,
                }
            )
            assert r_c2["ok"] is True and r_c2["result"]["turn_index"] == 2

            r_ping1 = _rpc({"op": "ping"})
            assert r_ping1["cached_ckpt"] == str(ckpt_a.resolve())

            # Swap model to ckpt_b cleanly
            r_c3 = _rpc(
                {
                    "op": "chat",
                    "session_id": "daemon_sess_b",
                    "message": "Hello model B.",
                    "ckpt_path": str(ckpt_b),
                    "max_new_tokens": 16,
                    "temperature": 0.0,
                    "reset": True,
                }
            )
            assert r_c3["ok"] is True and r_c3["result"]["tokens_m"] == 200.0

            r_ping2 = _rpc({"op": "ping"})
            assert r_ping2["cached_ckpt"] == str(ckpt_b.resolve())
        finally:
            if proc.stdin:
                proc.stdin.close()
            rc = proc.wait(timeout=10)
            assert rc == 0


def test_stratified_detemplated_sft_sampling() -> None:
    codec = StageEPlainChatCodec(DEFAULT_TOK_PATH)
    with tempfile.TemporaryDirectory(prefix="imm_v143_stratified_sft_") as td:
        root = Path(td)
        corp_dir = root / "corp"
        chat_dir = root / "chat"
        corp_dir.mkdir(parents=True, exist_ok=True)
        chat_dir.mkdir(parents=True, exist_ok=True)
        mini = H780MWSDTrunkLM(SMOKE_CPU_CONFIG)
        sft_rep = run_zero_crutch_sft_v143(
            mini,
            codec,
            corpus_dir=corp_dir,
            chat_corpus_dir=chat_dir,
            steps=25,
            batch_size=1,
            seq_len=32,
            lr_base=0.0001,
            replay_mix=0.0,
            device=torch.device("cpu"),
            seed=14355,
            smoke=True,
        )
        assert sft_rep["detemplated_sample_prob"] == 0.40
        assert sft_rep["tool_sample_prob"] == 0.10
        assert sft_rep["chat_sample_prob"] == 0.50
        det_draws = int(sft_rep["sampled_detemplated_draws"])
        tool_draws = int(sft_rep["sampled_tool_draws"])
        chat_draws = int(sft_rep["sampled_chat_draws"])
        total_draws = det_draws + tool_draws + chat_draws
        assert total_draws == 25
        assert det_draws >= 4 and chat_draws >= 5


def test_eval_h780m_zero_shot_accuracy_smoke() -> None:
    from imm_v1_43_h780m.eval_h780m_zero_shot_accuracy import run_h780m_zero_shot_eval

    with tempfile.TemporaryDirectory(prefix="imm_v143_eval_zs_") as td:
        root = Path(td)
        corp_dir = root / "corp"
        e2_dir = root / "e2"
        corp_dir.mkdir(parents=True, exist_ok=True)
        e2_dir.mkdir(parents=True, exist_ok=True)

        # Synthetic E2 JSONLs for isolated offline CPU test
        blimp_rows = [
            {"paradigm": "anaphor_gender_agreement", "sentence_good": "The cat sees itself.", "sentence_bad": "The cat sees herself."},
            {"paradigm": "anaphor_gender_agreement", "sentence_good": "The dog likes its toy.", "sentence_bad": "The dog likes their toy."},
            {"paradigm": "determiner_noun_agreement_1", "sentence_good": "This book is red.", "sentence_bad": "This books is red."},
            {"paradigm": "determiner_noun_agreement_1", "sentence_good": "These books are red.", "sentence_bad": "These book are red."},
        ]
        (e2_dir / "blimp.jsonl").write_text("\n".join(json.dumps(r) for r in blimp_rows) + "\n", encoding="utf-8")

        piqa_rows = [
            {"goal": "Boil water", "sol1": "Heat it in a kettle.", "sol2": "Put it in a freezer.", "label": 0},
            {"goal": "Keep paper dry", "sol1": "Submerge in lake.", "sol2": "Store in sealed folder.", "label": 1},
            {"goal": "Light a dark room", "sol1": "Turn on the lamp.", "sol2": "Close the curtains.", "label": 0},
            {"goal": "Open a locked door", "sol1": "Use the key.", "sol2": "Paint the wall.", "label": 0},
        ]
        (e2_dir / "piqa.jsonl").write_text("\n".join(json.dumps(r) for r in piqa_rows) + "\n", encoding="utf-8")

        arc_rows = [
            {"question": "What orbits the Earth?", "choice_labels": ["A", "B"], "choice_texts": ["The Moon", "Mars"], "answer_key": "A"},
            {"question": "Ice melts into what?", "choice_labels": ["A", "B"], "choice_texts": ["Sand", "Water"], "answer_key": "B"},
            {"question": "Plants need light for what?", "choice_labels": ["A", "B"], "choice_texts": ["Photosynthesis", "Rusting"], "answer_key": "A"},
            {"question": "Which is a metal?", "choice_labels": ["A", "B"], "choice_texts": ["Oxygen", "Iron"], "answer_key": "B"},
        ]
        (e2_dir / "arc_easy.jsonl").write_text("\n".join(json.dumps(r) for r in arc_rows) + "\n", encoding="utf-8")

        lambada_rows = [
            {"text": "She walked into the room and turned on the light"},
            {"text": "He opened the book and began to read"},
            {"text": "The sun rose brightly in the morning sky"},
            {"text": "They waited at the station for the train"},
        ]
        (e2_dir / "lambada.jsonl").write_text("\n".join(json.dumps(r) for r in lambada_rows) + "\n", encoding="utf-8")

        mini = H780MWSDTrunkLM(SMOKE_CPU_CONFIG)
        ckpt_p = root / "h780m_smoke.pt"
        with torch.no_grad():
            bf16_sd = {
                k: (v.cpu().to(dtype=torch.bfloat16) if v.is_floating_point() else v.cpu())
                for k, v in mini.state_dict().items()
            }
        torch.save(
            {
                "arch": ARCH_H780M_TRUNK,
                "config": dict(mini.config),
                "o1_state_bytes": int(mini.o1_state_bytes(1)),
                "tokens_m": 500,
                "model_state_dict": bf16_sd,
            },
            ckpt_p,
        )

        out_json = root / "out_eval.json"
        public_json = root / "public_eval.json"
        res = run_h780m_zero_shot_eval(
            ckpt_path=ckpt_p,
            device_str="cpu",
            batch_size=2,
            corpus_dir=corp_dir,
            e2_dir=e2_dir,
            tok_path=DEFAULT_TOK_PATH,
            out_json=out_json,
            public_json=public_json,
            smoke=True,
        )
        assert res["signed_by_model"] == "Gemini 4 Flash"
        assert res["zero_grad_verified"] is True
        assert isinstance(res["param_sha256"], str) and len(res["param_sha256"]) == 64
        assert res["ckpt_sha256"] == _sha256_file(ckpt_p)
        summary = res["macro_accuracy_summary"]
        for k in (
            "blimp_macro_acc_pct",
            "piqa_acc_norm_pct",
            "arc_easy_acc_norm_pct",
            "lambada_em_pct",
            "lambada_final_word_ppl",
            "val_ppl",
            "val_bpb",
            "mean_4bench_acc_pct",
        ):
            assert isinstance(summary[k], (int, float))
            assert math.isfinite(float(summary[k]))

        pub_text = public_json.read_text(encoding="utf-8")
        assert "/home/" not in pub_text
        pub_obj = json.loads(pub_text)
        assert pub_obj["ckpt_path"] == "h780m_smoke.pt"

        # Also exercise CLI invocation with --smoke
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PYTHON_ROOT)
        env["CUDA_VISIBLE_DEVICES"] = ""
        cli_pub = root / "cli_public.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "imm_v1_43_h780m.eval_h780m_zero_shot_accuracy",
                "--ckpt",
                str(ckpt_p),
                "--device",
                "cpu",
                "--batch-size",
                "2",
                "--corpus-dir",
                str(corp_dir),
                "--e2-dir",
                str(e2_dir),
                "--tok-path",
                str(DEFAULT_TOK_PATH),
                "--public-json",
                str(cli_pub),
                "--smoke",
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        assert "/home/" not in cli_pub.read_text(encoding="utf-8")

        # Hardening check (a): smoke=False with empty corpus_dir (missing val.bin) raises FileNotFoundError
        raised_missing_val = False
        try:
            run_h780m_zero_shot_eval(
                ckpt_path=ckpt_p,
                device_str="cpu",
                batch_size=2,
                corpus_dir=corp_dir,
                e2_dir=e2_dir,
                tok_path=DEFAULT_TOK_PATH,
                smoke=False,
            )
        except FileNotFoundError as exc:
            raised_missing_val = "val.bin" in str(exc)
        assert raised_missing_val, "Expected FileNotFoundError for missing val.bin when smoke=False"

        # Hardening check (b): cooldown_*M.pt style ckpt (schema v2, model_state only, no arch/config) loads strictly
        cd_style_ckpt = root / "cooldown_000500M.pt"
        torch.save(
            {
                "schema": "imm_v1_43_h780m_cooldown_ckpt_v2",
                "tokens_m": 500,
                "model_state": bf16_sd,
            },
            cd_style_ckpt,
        )
        loaded_cd, _, loaded_cd_toks = _load_model_for_promotion(cd_style_ckpt, device=torch.device("cpu"))
        assert isinstance(loaded_cd, H780MWSDTrunkLM)
        assert loaded_cd_toks == 500.0
        assert loaded_cd.o1_state_bytes(1) == int(mini.o1_state_bytes(1))
        cd_res = run_h780m_zero_shot_eval(
            ckpt_path=cd_style_ckpt,
            device_str="cpu",
            batch_size=2,
            corpus_dir=corp_dir,
            e2_dir=e2_dir,
            tok_path=DEFAULT_TOK_PATH,
            smoke=True,
        )
        assert cd_res["zero_grad_verified"] is True


def main() -> int:
    tests = [
        ("test_ast_zero_crutch_v143", test_ast_zero_crutch_v143),
        ("test_preflight_math_promoter", test_preflight_math_promoter),
        ("test_atomic_symlink_and_incumbent_protection", test_atomic_symlink_and_incumbent_protection),
        ("test_end_to_end_smoke_promotion", test_end_to_end_smoke_promotion),
        ("test_chat_session_cli_h780m_and_backward_compat", test_chat_session_cli_h780m_and_backward_compat),
        ("test_h780m_trunk_smoke_promotion_and_chat_turn", test_h780m_trunk_smoke_promotion_and_chat_turn),
        ("test_cpu_offload_svd_and_cooldown_ckpt_resume", test_cpu_offload_svd_and_cooldown_ckpt_resume),
        ("test_eval_term_disjointness_audit", test_eval_term_disjointness_audit),
        ("test_detemplated_sft_v2_and_eval_leak_filter", test_detemplated_sft_v2_and_eval_leak_filter),
        ("test_gate2b_oov_slang_and_role_sep", test_gate2b_oov_slang_and_role_sep),
        ("test_warm_from_cooldown_ckpt_cli_and_pipeline", test_warm_from_cooldown_ckpt_cli_and_pipeline),
        ("test_chat_cli_enriched_minting_and_serve_jsonl", test_chat_cli_enriched_minting_and_serve_jsonl),
        ("test_stratified_detemplated_sft_sampling", test_stratified_detemplated_sft_sampling),
        ("test_eval_h780m_zero_shot_accuracy_smoke", test_eval_h780m_zero_shot_accuracy_smoke),
    ]
    for name, fn in tests:
        t0 = time.perf_counter()
        fn()
        print(f"[PASS] {name} ({time.perf_counter() - t0:.2f}s)")
    print(f"[ALL PASS] test_v1_43_promoter.py ({len(tests)}/{len(tests)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
