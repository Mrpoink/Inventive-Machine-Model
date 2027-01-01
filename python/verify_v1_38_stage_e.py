"""Independent Verification Harness for IMM v1.38 Stage E (16K-BPE General Mixture & Zero-Shot E2)."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import ast
import json
import math
from pathlib import Path
from typing import Any

import torch

from imm_v1_38_precursor.models_1_38 import (
    V138_TIERS,
    build_v138_model,
    check_ast_zero_scaffold_v138_models,
    enforce_strict_fp32,
)
from imm_v1_38_precursor.telemetry_1_38 import measure_o1_state_bytes
from imm_v1_38_stage_e import BOS_ID, EOS_ID, PAD_ID, SIGNED_BY_MODEL, STAGE_E_ARMS, UNK_ID, VOCAB_SIZE_E
from imm_v1_38_stage_e.e2_evaluators import assert_zero_grad_eval
from imm_v1_38_stage_e.run_stage_e_general_lm import (
    BASE_S250K_FF_ROT,
    build_stage_e_optimizer,
    build_stage_e_plan,
    configure_determinism,
    run_smoke_suite,
)
from imm_v1_38_stage_e.stage_e_corpus import (
    DEFAULT_E2_DIR,
    DEFAULT_STAGE_E_CORPUS_DIR,
    DEFAULT_TOKENIZER_DATA_PATH,
    DEFAULT_TOKENIZER_PUBLIC_PATH,
    PUBLIC_STAGE_E_DIR,
    atomic_write_json,
    sha256_file,
    utc_now_iso,
    verify_corpus_decontamination,
    verify_tokenizer_roundtrip,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_MODELS_1_38_SHA256 = "fe72aa65cd52df109beb51fe45dada8cedc9912ac82ba39e829191a5e3256ef5"


def _check_ast_stage_e_modules(banned: list[str]) -> dict[str, Any]:
    pkg_dir = REPO_ROOT / "python" / "imm_v1_38_stage_e"
    target_files = (
        "__init__.py",
        "stage_e_corpus.py",
        "e2_evaluators.py",
        "run_stage_e_general_lm.py",
    )
    banned_set = set(banned)
    violations: list[str] = []
    for fname in target_files:
        fp = pkg_dir / fname
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=fname)
        for node in ast.walk(tree):
            ln = getattr(node, "lineno", 0)
            if isinstance(node, ast.Attribute) and node.attr in banned_set:
                violations.append(f"{fname}:{ln} .{node.attr}")
            elif isinstance(node, ast.Name) and node.id in banned_set:
                violations.append(f"{fname}:{ln} {node.id}")
    return {"passed": len(violations) == 0, "violations": violations}


def _assert_finite(obj: Any, loc: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float at {loc}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{loc}[{i}]")


def verify_stage_e(
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    skip_smoke: bool = False,
) -> dict[str, Any]:
    enforce_strict_fp32()
    configure_determinism(101)
    failures: list[str] = []

    def _chk(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Precursor & invariants SHA-256 locks
    m_sha = sha256_file(REPO_ROOT / "python" / "imm_v1_38_precursor" / "models_1_38.py")
    _chk(m_sha == EXPECTED_MODELS_1_38_SHA256, f"models_1_38.py SHA mismatch: {m_sha}")

    precursor_ast = check_ast_zero_scaffold_v138_models()
    _chk(bool(precursor_ast["passed"]), f"Precursor AST scaffold violation: {precursor_ast}")

    inv_p = PUBLIC_STAGE_E_DIR / "IMMUTABLE_STAGE_E_INVARIANTS.json"
    inv_lock_p = PUBLIC_STAGE_E_DIR / "stage_e_invariants_sha256.json"
    _chk(inv_p.exists() and inv_lock_p.exists(), "Missing Stage E invariants or SHA lock")
    inv = json.loads(inv_p.read_text(encoding="utf-8"))
    inv_lock = json.loads(inv_lock_p.read_text(encoding="utf-8"))
    _chk(sha256_file(inv_p) == inv_lock.get("sha256"), "Stage E invariants SHA mismatch")
    _chk(inv.get("vocab_size") == 16384, f"vocab_size={inv.get('vocab_size')}")
    _chk(inv.get("chinchilla_tok_per_param") == 20, f"chinchilla={inv.get('chinchilla_tok_per_param')}")
    _chk(inv.get("queue_default_status") == "HOLD_AFTER_STAGE_D", f"queue_status={inv.get('queue_default_status')}")
    _chk(inv.get("signed_by_model") == SIGNED_BY_MODEL, f"signed_by_model={inv.get('signed_by_model')}")

    # 2. Stage E AST zero-scaffold check
    stage_e_ast = _check_ast_stage_e_modules(inv["banned_ast_calls"])
    _chk(bool(stage_e_ast["passed"]), f"Stage E AST scaffold violations: {stage_e_ast['violations']}")

    # 3. 16,384-BPE tokenizer SHA & lossless round-trip
    _chk(DEFAULT_TOKENIZER_PUBLIC_PATH.exists(), "Missing public tokenizer_1_38_bpe16k.json")
    _chk(DEFAULT_TOKENIZER_DATA_PATH.exists(), "Missing data tokenizer_1_38_bpe16k.json")
    tok_pub_sha = sha256_file(DEFAULT_TOKENIZER_PUBLIC_PATH)
    tok_dat_sha = sha256_file(DEFAULT_TOKENIZER_DATA_PATH)
    _chk(tok_pub_sha == tok_dat_sha, f"Public vs data tokenizer SHA mismatch: {tok_pub_sha} != {tok_dat_sha}")
    rt_receipt = verify_tokenizer_roundtrip(DEFAULT_TOKENIZER_PUBLIC_PATH, None)
    _chk(bool(rt_receipt["all_roundtrips_passed"]), f"Tokenizer roundtrip failed: {rt_receipt}")
    _chk(rt_receipt["special_token_ids"].get("<PAD>") == PAD_ID, "PAD_ID mismatch")
    _chk(rt_receipt["special_token_ids"].get("<BOS>") == BOS_ID, "BOS_ID mismatch")
    _chk(rt_receipt["special_token_ids"].get("<EOS>") == EOS_ID, "EOS_ID mismatch")
    _chk(rt_receipt["special_token_ids"].get("<UNK>") == UNK_ID, "UNK_ID mismatch")

    # 4. E2 Offline Benchmarks SHA & counts
    e2_manifest_p = e2_dir / "e2_benchmarks_manifest_sha256.json"
    _chk(e2_manifest_p.exists(), "Missing e2_benchmarks_manifest_sha256.json")
    e2_manifest = json.loads(e2_manifest_p.read_text(encoding="utf-8")) if e2_manifest_p.exists() else {}
    if e2_manifest:
        bms = e2_manifest["benchmarks"]
        _chk(bms["blimp"]["paradigm_count"] == 67, f"BLiMP paradigms={bms['blimp']['paradigm_count']}")
        for bname, info in bms.items():
            bp = e2_dir / info["file"]
            _chk(bp.exists() and sha256_file(bp) == info["sha256"], f"E2 benchmark SHA mismatch for {bname}")

    # 5. E1 Corpus SHA, disk cap < 20 GB, >= 205M train tokens, & 0 contamination
    c_manifest_p = corpus_dir / "stage_e_corpus_manifest_sha256.json"
    _chk(c_manifest_p.exists(), "Missing stage_e_corpus_manifest_sha256.json")
    c_manifest = json.loads(c_manifest_p.read_text(encoding="utf-8")) if c_manifest_p.exists() else {}
    decontam_audit: dict[str, Any] = {}
    if c_manifest:
        _chk(c_manifest["vocab_size"] == VOCAB_SIZE_E, "Corpus manifest vocab mismatch")
        _chk(c_manifest["tokenizer_sha256"] == tok_pub_sha, "Corpus tokenizer SHA mismatch")
        _chk(c_manifest["disk_usage_gb"] < 20.0, f"Disk usage {c_manifest['disk_usage_gb']} >= 20 GB")
        tr_info = c_manifest["splits"]["train"]
        val_info = c_manifest["splits"]["val"]
        _chk(tr_info["tokens"] >= 205_000_000, f"train tokens={tr_info['tokens']} < 205M")
        _chk(sha256_file(corpus_dir / tr_info["file"]) == tr_info["sha256"], "train.bin SHA mismatch")
        _chk(sha256_file(corpus_dir / val_info["file"]) == val_info["sha256"], "val.bin SHA mismatch")
        for dom, tinfo in c_manifest["splits"]["test"].items():
            _chk(sha256_file(corpus_dir / tinfo["file"]) == tinfo["sha256"], f"{dom} test.bin SHA mismatch")
        decontam_audit = verify_corpus_decontamination(
            corpus_dir=corpus_dir,
            e2_dir=e2_dir,
            tok_path=DEFAULT_TOKENIZER_PUBLIC_PATH,
            max_train_windows=512,
            window_tokens=2048,
        )
        _chk(decontam_audit["contamination_hits"] == 0, f"Contamination hits={decontam_audit['contamination_hits']}")

    # 6. 16,384-BPE .generate() vs forward_lm() parity <= 1e-5 & O(1) bytes across all 3 arms
    dev = torch.device("cpu")
    parity_report: dict[str, Any] = {}
    o1_report: dict[str, Any] = {}
    prompt = torch.tensor([[BOS_ID, 42, 17, 1024, 512, 9999, 16380, 11]], dtype=torch.long, device=dev)
    for arm_name, cand in STAGE_E_ARMS:
        mod = build_v138_model(cand, tier_name="S_250k", device=dev, vocab_size=VOCAB_SIZE_E, enforce_band=True)
        mod.eval()
        with torch.no_grad():
            out_ids, gen_logits = mod.generate(
                prompt,
                max_new_tokens=6,
                eos_token_id=None,
                temperature=0.0,
                return_logits=True,
            )
            fwd_logits, _ = mod.forward_lm(out_ids[:, :-1])
            fwd_slice = fwd_logits[:, prompt.shape[1] - 1 :, :]
            max_diff = float((gen_logits - fwd_slice).abs().max().item())
        parity_report[arm_name] = max_diff
        _chk(max_diff <= 1e-5, f"Generate parity {arm_name}={max_diff:.3e} > 1e-5")

        if arm_name != "CausalTF-RoPE-Fair-LM":
            o1_m = measure_o1_state_bytes(mod, dev, len_a=16, len_b=1024)
            o1_report[arm_name] = o1_m
            _chk(o1_m["o1_byte_diff"] == 0, f"O(1) byte diff {arm_name}={o1_m['o1_byte_diff']}")

    # 7. 1/m_ff muP LR scaling check on M_1M IMM-PureLM
    m1m_imm = build_v138_model(
        "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
        tier_name="M_1M",
        device=dev,
        vocab_size=VOCAB_SIZE_E,
        enforce_band=True,
    )
    lr_base_m1m = float(V138_TIERS["M_1M"]["lr_base"])
    opt_m1m = build_stage_e_optimizer(m1m_imm, lr_base=lr_base_m1m, weight_decay=0.01, fix_l0_ff2_mup=True)
    ff2_w = m1m_imm.l0_rot.ff2.weight
    ff2_lr = None
    for grp in opt_m1m.param_groups:
        if any(p is ff2_w for p in grp["params"]):
            ff2_lr = float(grp["lr"])
            break
    expected_ff2_lr = lr_base_m1m * (BASE_S250K_FF_ROT / float(ff2_w.shape[1]))
    mup_diff = abs((ff2_lr or 0.0) - expected_ff2_lr)
    _chk(ff2_lr is not None and mup_diff < 1e-12, f"1/m_ff LR mismatch: got={ff2_lr}, exp={expected_ff2_lr}")

    # 8. E2 torch.no_grad() immutability guard negative tests (must block all 4 grad/optim ops)
    def _run_e2_guard_probe(probe_fn: Any) -> bool:
        try:
            assert_zero_grad_eval(m1m_imm, probe_fn)
        except RuntimeError as exc:
            return "ZERO_GRAD_VIOLATION" in str(exc)
        return False

    def _bad_tensor_backward(m: torch.nn.Module) -> None:
        with torch.enable_grad():
            x = torch.tensor([[BOS_ID, 5, 6]], dtype=torch.long)
            lg, _ = m.forward_lm(x)
            lg.sum().backward()

    def _bad_autograd_backward(m: torch.nn.Module) -> None:
        with torch.enable_grad():
            x = torch.tensor([[BOS_ID, 5, 6]], dtype=torch.long)
            lg, _ = m.forward_lm(x)
            torch.autograd.backward(lg.sum())

    def _bad_autograd_grad(m: torch.nn.Module) -> None:
        with torch.enable_grad():
            p = next(m.parameters())
            x = torch.tensor([[BOS_ID, 5, 6]], dtype=torch.long)
            lg, _ = m.forward_lm(x)
            torch.autograd.grad(lg.sum(), p)

    def _bad_optimizer_step(m: torch.nn.Module) -> None:
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        opt.step()

    def _bad_base_optimizer_step(m: torch.nn.Module) -> None:
        torch.optim.Optimizer.step(None)  # type: ignore[arg-type]

    guard_blocked_backward = _run_e2_guard_probe(_bad_tensor_backward)
    guard_blocked_autograd_backward = _run_e2_guard_probe(_bad_autograd_backward)
    guard_blocked_autograd_grad = _run_e2_guard_probe(_bad_autograd_grad)
    guard_blocked_optimizer_step = _run_e2_guard_probe(_bad_optimizer_step)
    guard_blocked_base_optimizer_step = _run_e2_guard_probe(_bad_base_optimizer_step)
    _chk(guard_blocked_backward, "assert_zero_grad_eval failed to block Tensor.backward()")
    _chk(guard_blocked_autograd_backward, "assert_zero_grad_eval failed to block autograd.backward()")
    _chk(guard_blocked_autograd_grad, "assert_zero_grad_eval failed to block autograd.grad()")
    _chk(guard_blocked_optimizer_step, "assert_zero_grad_eval failed to block Optimizer.step() subclass")
    _chk(guard_blocked_base_optimizer_step, "assert_zero_grad_eval failed to block torch.optim.Optimizer.step()")

    # 9. Queue plan JSON validation
    plan = build_stage_e_plan(corpus_dir=corpus_dir, e2_dir=e2_dir)
    atomic_write_json(PUBLIC_STAGE_E_DIR / "stage_e_queue_plan.json", plan)
    _chk(plan["queue_default_status"] == "HOLD_AFTER_STAGE_D", "Plan queue_default_status mismatch")
    for pjob in plan["jobs"]:
        pcmd = str(pjob.get("cmd") or "")
        _chk(
            ".venv/bin/python" in pcmd and "PYTHONPATH=" in pcmd and "--device auto" in pcmd,
            f"Stage-E plan cmd missing venv/PYTHONPATH/--device auto: {pcmd}",
        )
    w_anc = plan["waves"]["E1-Anchor"]["est_dual_gpu_wall_h"]
    w_full = plan["waves"]["E1-Confirm"]["est_full_e1_dual_gpu_wall_h"]
    _chk(18.0 <= w_anc <= 22.0, f"Wave E1-Anchor est_h={w_anc} outside [18, 22]")
    _chk(55.0 <= w_full <= 62.0, f"Wave E1-Full est_h={w_full} outside [55, 62]")

    # 10. <90s CPU --smoke + SIGKILL resume_loss_diff == 0.0
    smoke_summary: dict[str, Any] = {}
    if not skip_smoke:
        smoke_summary = run_smoke_suite(out_dir=PUBLIC_STAGE_E_DIR, corpus_dir=corpus_dir, e2_dir=e2_dir)
        _chk(bool(smoke_summary["passed"]), f"Smoke suite failed: {smoke_summary}")
        _chk(smoke_summary["wall_s"] < 90.0, f"Smoke wall_s={smoke_summary['wall_s']:.2f}s >= 90s")
        _chk(
            smoke_summary["sigkill_resume"]["resume_loss_diff"] == 0.0,
            f"SIGKILL resume_loss_diff={smoke_summary['sigkill_resume']['resume_loss_diff']}",
        )

    report = {
        "schema": "imm_v1_38_stage_e_verify_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "PASS": len(failures) == 0,
        "failures": len(failures),
        "failure_messages": failures,
        "models_1_38_sha256": m_sha,
        "tokenizer_sha256": tok_pub_sha,
        "tokenizer_roundtrip_passed": bool(rt_receipt["all_roundtrips_passed"]),
        "e2_benchmarks": {
            k: v["example_count"] for k, v in e2_manifest.get("benchmarks", {}).items()
        },
        "e1_corpus": {
            "train_tokens": c_manifest.get("splits", {}).get("train", {}).get("tokens", 0),
            "val_tokens": c_manifest.get("splits", {}).get("val", {}).get("tokens", 0),
            "disk_usage_gb": c_manifest.get("disk_usage_gb", 0.0),
            "decontam_audit": decontam_audit,
        },
        "generate_vs_forward_parity_16k": parity_report,
        "o1_state_bytes_16k": o1_report,
        "mup_l0_ff2_lr_m1m": {"actual": ff2_lr, "expected": expected_ff2_lr, "diff": mup_diff},
        "zero_grad_guard_checks": {
            "tensor_backward_blocked": guard_blocked_backward,
            "autograd_backward_blocked": guard_blocked_autograd_backward,
            "autograd_grad_blocked": guard_blocked_autograd_grad,
            "optimizer_step_blocked": guard_blocked_optimizer_step,
            "base_optimizer_step_blocked": guard_blocked_base_optimizer_step,
        },
        "queue_plan_summary": plan["waves"],
        "smoke_summary": smoke_summary,
    }
    _assert_finite(report)
    atomic_write_json(PUBLIC_STAGE_E_DIR / "verify_v1_38_stage_e.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify IMM v1.38 Stage E Suite")
    parser.add_argument("--corpus-dir", type=str, default=str(DEFAULT_STAGE_E_CORPUS_DIR))
    parser.add_argument("--e2-dir", type=str, default=str(DEFAULT_E2_DIR))
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()

    rep = verify_stage_e(
        corpus_dir=Path(args.corpus_dir),
        e2_dir=Path(args.e2_dir),
        skip_smoke=args.skip_smoke,
    )
    print(json.dumps({"PASS": rep["PASS"], "failures": rep["failures"], "failure_messages": rep["failure_messages"]}, indent=2))
    if not rep["PASS"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
