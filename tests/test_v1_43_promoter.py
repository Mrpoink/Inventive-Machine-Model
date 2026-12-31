"""CPU unit & smoke tests for IMM v1.43 Rolling Milestone Cooldown, SFT & Live Promoter."""

from __future__ import annotations

import ast
import json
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

from imm_v1_38_stage_e.chat_session_cli import run_chat_cli_turn
from imm_v1_40_zero_crutch import VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import build_v140_model
from imm_v1_43_h780m import H780M_MAX_VRAM_MIB
from imm_v1_43_h780m.ast_zero_crutch_v143 import (
    scan_python_file_v143,
    validate_preflight_math_v143,
)
from imm_v1_43_h780m.h780m_wsd_trunk import (
    IMMH780MTrunkLM as H780MWSDTrunkLM,
    SMOKE_CPU_CONFIG,
)
from imm_v1_43_h780m.milestone_sidecar_promoter import (
    ARCH_H780M_TRUNK,
    CHECKPOINT_FORMAT_H780M,
    CPUOffloadSmoothSVDProjector,
    DEFAULT_TOK_PATH,
    H780M_MINI_SMOKE_CONFIG,
    IMMH780MTrunkLM,
    _cooldown_corpus_fingerprint,
    _load_model_for_promotion,
    _save_cooldown_cache,
    _try_load_cooldown_cache,
    atomic_symlink,
    build_preflight_math_promoter,
    compute_promotion_composite,
    promote_milestone_atomically,
    run_milestone_pipeline,
    run_smoke_isolated,
    seed_baseline_champion,
    write_preflight_math_promoter,
)

PROMOTER_PATH = PYTHON_ROOT / "imm_v1_43_h780m" / "milestone_sidecar_promoter.py"


def test_ast_zero_crutch_v143() -> None:
    for target in (PROMOTER_PATH, Path(__file__).resolve()):
        violations = scan_python_file_v143(target)
        assert violations == [], f"AST violations in {target.name}: {violations}"

    tree = ast.parse(PROMOTER_PATH.read_text(encoding="utf-8"))
    forbidden_attrs = {"clamp", "clamp_", "masked_fill", "masked_fill_", "logdet", "slogdet", "detach"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_attrs, f"Forbidden tensor scaffold attr {node.attr}"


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


def main() -> int:
    tests = [
        ("test_ast_zero_crutch_v143", test_ast_zero_crutch_v143),
        ("test_preflight_math_promoter", test_preflight_math_promoter),
        ("test_atomic_symlink_and_incumbent_protection", test_atomic_symlink_and_incumbent_protection),
        ("test_end_to_end_smoke_promotion", test_end_to_end_smoke_promotion),
        ("test_chat_session_cli_h780m_and_backward_compat", test_chat_session_cli_h780m_and_backward_compat),
        ("test_h780m_trunk_smoke_promotion_and_chat_turn", test_h780m_trunk_smoke_promotion_and_chat_turn),
        ("test_cpu_offload_svd_and_cooldown_ckpt_resume", test_cpu_offload_svd_and_cooldown_ckpt_resume),
    ]
    for name, fn in tests:
        t0 = time.perf_counter()
        fn()
        print(f"[PASS] {name} ({time.perf_counter() - t0:.2f}s)")
    print(f"[ALL PASS] test_v1_43_promoter.py ({len(tests)}/{len(tests)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
