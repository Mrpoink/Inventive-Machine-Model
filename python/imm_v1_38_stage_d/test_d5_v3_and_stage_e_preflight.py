"""CPU-only pre-flight unit tests & MBPP/HumanEval contamination audit for Phase D5_v3 & Stage-E."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer

from imm_v1_38_precursor.models_1_38 import V138_TIERS, build_v138_model, enforce_strict_fp32
from imm_v1_38_stage_d import SIGNED_BY_MODEL
from imm_v1_38_stage_d.phase_d5_code import _load_jsonl
from imm_v1_38_stage_d.phase_d5_v3_multiepoch import (
    DEFAULT_D5_V3_EOS_WEIGHT,
    DEFAULT_D5_V3_EVAL_CODE_N,
    DEFAULT_D5_V3_LAMBDA_ANCHOR,
    DEFAULT_D5_V3_LR_MULT,
    DEFAULT_D5_V3_MAX_GEN_TOKENS,
    DEFAULT_D5_V3_REPLAY_MIX,
    DEFAULT_D5_V3_STEP_BUDGETS,
    StageE16kCodec,
    _select_unfiltered_code_test_rows,
    _weighted_masked_sft_ce_with_eos,
    run_d5_v3_multiepoch_job,
    run_phase_d5_v3_suite,
)
from imm_v1_38_stage_d.pretrained_loader import sanitize_receipt_path
from imm_v1_38_stage_d.stage_d_corpora import CODE_CORPUS_DIR
from imm_v1_38_stage_d.tokenizer_codec import StageDTokenizerCodec
from imm_v1_38_stage_e import EOS_ID as EOS_ID_E, VOCAB_SIZE_E
from imm_v1_38_stage_e.run_stage_e2_readout import (
    eval_stage_e_k_shot_icl,
    eval_stage_e_spd8_abstention,
    poll_for_stage_e_checkpoint,
    resolve_stage_e_checkpoint,
    run_stage_e2_readout,
)
from imm_v1_38_stage_e.run_stage_e_general_lm import (
    BASE_S250K_FF_ROT,
    _milestone_ckpt_filename,
    build_stage_e_optimizer,
    run_single_job,
)
from imm_v1_38_stage_e.stage_e_corpus import (
    DEFAULT_E2_DIR,
    DEFAULT_STAGE_E_CORPUS_DIR,
    DEFAULT_TOKENIZER_PUBLIC_PATH,
    PUBLIC_STAGE_E_DIR,
    DecontamIndex,
    atomic_write_json,
    utc_now_iso,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
INVARIANTS_D_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_d" / "IMMUTABLE_STAGE_D_INVARIANTS.json"
INVARIANTS_E_PATH = PUBLIC_STAGE_E_DIR / "IMMUTABLE_STAGE_E_INVARIANTS.json"
EXTRA_BANNED_AST_OPS: tuple[str, ...] = ("nan_to_num", "argmin", "clip")


def run_stage_e_code_contamination_audit(
    *,
    stage_e_corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    code_corpus_dir: Path = CODE_CORPUS_DIR,
    tok_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH,
    out_path: Path = PUBLIC_STAGE_E_DIR / "stage_e_preflight_contamination_audit.json",
) -> dict[str, Any]:
    """Scan Stage-E corpus .bin shards against held-out MBPP/HumanEval/curated test.jsonl for 0 overlap."""
    t0 = time.perf_counter()
    tok = Tokenizer.from_file(str(tok_path))
    test_rows = _load_jsonl(code_corpus_dir / "test.jsonl")

    decontam_idx = DecontamIndex()
    probe_u64: list[int] = []
    probe_map: dict[int, list[tuple[str, str, str, np.ndarray]]] = {}
    cat_counts: dict[str, int] = {}

    for row in test_rows:
        cat = str(row.get("category", "default"))
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        p_txt = str(row.get("prompt", "")).strip()
        s_txt = str(row.get("solution", "")).strip()
        if p_txt:
            decontam_idx.add_text(p_txt)
        if s_txt:
            decontam_idx.add_text(s_txt)
        for field, txt in (("prompt", p_txt), ("solution", s_txt)):
            if not txt:
                continue
            ids = tok.encode(txt).ids
            if len(ids) >= 12:
                s_idx = 2 if len(ids) >= 16 else 0
                sub = ids[s_idx : s_idx + 12]
            else:
                sub = ids
            if len(sub) >= 4:
                arr = np.asarray(sub[:4], dtype=np.uint16)
                u64 = int(arr.view(np.uint64)[0])
                probe_u64.append(u64)
                probe_map.setdefault(u64, []).append(
                    (str(row.get("id", "")), cat, field, np.asarray(sub, dtype=np.uint16))
                )

    probe_arr = np.unique(np.asarray(probe_u64, dtype=np.uint64))
    shards = ("train.bin", "val.bin", "test_web_edu.bin", "test_code.bin", "test_math.bin", "test_chat.bin")
    tokens_scanned = 0
    probe_hits = 0
    contamination_hits: list[dict[str, Any]] = []

    for fname in shards:
        shard_p = stage_e_corpus_dir / fname
        if not shard_p.exists():
            continue
        mm = np.memmap(shard_p, dtype=np.uint16, mode="r")
        n_tok = int(mm.size)
        tokens_scanned += n_tok
        chunk_sz = 16_000_000
        for start in range(0, n_tok - 4, chunk_sz):
            end = start + chunk_sz + 16
            if end > n_tok:
                end = n_tok
            sub_mm = np.asarray(mm[start:end], dtype=np.uint16)
            raw_b = sub_mm.tobytes()
            for off in range(4):
                lim = ((len(raw_b) - off * 2) // 8) * 8
                if lim <= 0:
                    continue
                u64_view = np.frombuffer(raw_b, dtype=np.uint64, count=lim // 8, offset=off * 2)
                mask = np.isin(u64_view, probe_arr)
                if bool(np.any(mask)):
                    for pos_i in np.nonzero(mask)[0]:
                        tok_pos = int(pos_i) * 4 + off
                        val = int(u64_view[pos_i])
                        for rid, rcat, rfield, rsub in probe_map[val]:
                            if tok_pos + len(rsub) <= len(sub_mm) and bool(
                                np.array_equal(sub_mm[tok_pos : tok_pos + len(rsub)], rsub)
                            ):
                                probe_hits += 1
                                lo = tok_pos - 128 if tok_pos >= 128 else 0
                                hi = tok_pos + 256 if tok_pos + 256 <= len(sub_mm) else len(sub_mm)
                                dec = tok.decode([int(x) for x in sub_mm[lo:hi]], skip_special_tokens=True)
                                if decontam_idx.is_contaminated(dec):
                                    contamination_hits.append(
                                        {
                                            "shard": fname,
                                            "token_offset": int(start + tok_pos),
                                            "test_id": rid,
                                            "category": rcat,
                                            "field": rfield,
                                        }
                                    )

    audit = {
        "schema": "imm_v1_38_stage_e_code_contamination_audit_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "stage_e_corpus_dir": sanitize_receipt_path(stage_e_corpus_dir),
        "code_test_source": sanitize_receipt_path(code_corpus_dir / "test.jsonl"),
        "tokenizer_source": sanitize_receipt_path(tok_path),
        "test_problems_checked": int(len(test_rows)),
        "test_categories": cat_counts,
        "shards_scanned": list(shards),
        "tokens_scanned": int(tokens_scanned),
        "token_12gram_probe_hits": int(probe_hits),
        "exact_or_13gram_contamination_hits": int(len(contamination_hits)),
        "contamination_examples": contamination_hits,
        "passed": len(contamination_hits) == 0,
        "wall_s": float(time.perf_counter() - t0),
    }
    atomic_write_json(out_path, audit)
    return audit


def test_d5_v3_hyperparams_unfiltered_and_metrics() -> None:
    enforce_strict_fp32()
    dev = torch.device("cpu")

    # 1. Verify D5_v3 canonical hyperparameters
    assert DEFAULT_D5_V3_STEP_BUDGETS == (384, 1536, 3072)
    assert int(DEFAULT_D5_V3_MAX_GEN_TOKENS) == 320
    assert int(DEFAULT_D5_V3_EVAL_CODE_N) == 64
    assert abs(float(DEFAULT_D5_V3_LR_MULT) - 0.14) < 1e-12
    assert abs(float(DEFAULT_D5_V3_REPLAY_MIX) - 0.35) < 1e-12
    assert abs(float(DEFAULT_D5_V3_LAMBDA_ANCHOR) - 1e-3) < 1e-12
    assert abs(float(DEFAULT_D5_V3_EOS_WEIGHT) - 4.0) < 1e-12

    # 2. Verify unfiltered stratified selection retains BOTH short (<=80) & long (>80 and >160) solutions
    codec_d = StageDTokenizerCodec()
    all_te_rows = _load_jsonl(CODE_CORPUS_DIR / "test.jsonl")
    sel64 = _select_unfiltered_code_test_rows(all_te_rows, 64)
    assert len(sel64) == 64
    sol_lens = [len(codec_d.encode(r["turns"][-1]["content"])) + 1 for r in sel64]
    assert any(l <= 80 for l in sol_lens), "Expected short <=80 tok rows in unfiltered sample"
    assert any(l > 80 for l in sol_lens), "Expected long >80 tok rows in unfiltered sample"
    assert any(l > 160 for l in sol_lens), "Expected long >160 tok rows in unfiltered sample (zero length filtering!)"

    # Verify identical selection across repeated calls
    sel64_b = _select_unfiltered_code_test_rows(all_te_rows, 64)
    assert [r["id"] for r in sel64] == [r["id"] for r in sel64_b]

    # 3. Verify EOS loss up-weighting respects explicit eos_token_id (EOS=2 for 16K vs EOS=3 for 2K)
    logits = torch.tensor(
        [[[0.0, 0.0, 4.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]],
        dtype=torch.float32,
    )
    inp = torch.tensor([[1, 2, 3]], dtype=torch.long)
    mask = torch.tensor([[True, True, True]], dtype=torch.bool)
    ce_eos2 = float(_weighted_masked_sft_ce_with_eos(logits, inp, mask, eos_token_id=2, eos_loss_weight=4.0).item())
    ce_eos3 = float(_weighted_masked_sft_ce_with_eos(logits, inp, mask, eos_token_id=3, eos_loss_weight=4.0).item())
    assert ce_eos2 < ce_eos3, "Expected explicit eos_token_id weighting to differentiate EOS=2 vs EOS=3"

    # 4. Run continuous multi-epoch D5_v3 suite on XS_125k across (1, 2) steps for both 2048 & 16384 codecs
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "d5_v3_out"
        rep_imm = run_phase_d5_v3_suite(
            out_dir=out_dir,
            dev=dev,
            arms=("IMM-PureLM",),
            seeds=(101,),
            tier="XS_125k",
            step_budgets=(1, 2),
            max_gen_tokens=8,
            output_name="d5_v3_imm.json",
            eval_code_n=6,
            eval_p3_n=1,
            eval_pytrace_n=1,
            batch_size=2,
            grad_accum=1,
            seq_cap=64,
            skip_pg19_replay=True,
            train_limit=8,
        )
        assert len(rep_imm["jobs"]) == 2
        j1, j2 = rep_imm["jobs"]
        assert int(j1["sft_steps"]) == 1 and int(j2["sft_steps"]) == 2
        assert j1["code_examples_seen"] == 2 and j2["code_examples_seen"] == 4
        assert abs(j2["effective_code_epochs"] - (4.0 / float(j2["code_train_size"]))) < 1e-12
        for j in (j1, j2):
            assert j["unfiltered_test_eval"] is True
            assert "short_le_80_tok" in j["length_breakdown"]
            assert "long_gt_80_tok" in j["length_breakdown"]
            assert abs((j["truncation_at_max_tokens_rate"] + j["code_eos_rate"]) - 1.0) < 1e-9
            assert "pg19_forgetting_le_15_pct" in j
            assert abs(j["pg19_replay_mix"] - 0.35) < 1e-12
            assert abs(j["lambda_anchor"] - 1e-3) < 1e-12
            assert abs(j["eos_loss_weight"] - 4.0) < 1e-12

        shared_p = out_dir / "d5_v3_summary.json"
        shared_imm = json.loads(shared_p.read_text(encoding="utf-8"))
        assert shared_imm["readout_status"] == "IMM_FIRST_INITIAL_READOUT"
        assert shared_imm["dashboard_banner"] == "[IMM-FIRST INITIAL READOUT]"
        assert shared_imm["signed_by_model"] == SIGNED_BY_MODEL
        assert "/home/" not in shared_p.read_text(encoding="utf-8")

        # Merge remaining two arms into shared summary -> FULL_3ARM_COMPLETE
        rep_base = run_phase_d5_v3_suite(
            out_dir=out_dir,
            dev=dev,
            arms=("GatedDeltaNet-Fair-LM", "CausalTF-RoPE-Fair-LM"),
            seeds=(101,),
            tier="XS_125k",
            step_budgets=(1, 2),
            max_gen_tokens=8,
            output_name="d5_v3_baselines.json",
            eval_code_n=6,
            eval_p3_n=1,
            eval_pytrace_n=1,
            batch_size=2,
            grad_accum=1,
            seq_cap=64,
            skip_pg19_replay=True,
            train_limit=8,
        )
        assert len(rep_base["jobs"]) == 4
        shared_full = json.loads(shared_p.read_text(encoding="utf-8"))
        assert shared_full["readout_status"] == "FULL_3ARM_COMPLETE"
        assert shared_full["dashboard_banner"] == "[FULL 3-ARM]"

        # Test Stage-E 16384-vocab checkpoint loading & SFT in phase_d5_v3_multiepoch
        ckpt_16k = Path(td) / "stage_e_xs.pt"
        m_e = build_v138_model(
            "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
            tier_name="XS_125k",
            device=dev,
            vocab_size=VOCAB_SIZE_E,
        )
        torch.save({"model": m_e.state_dict(), "step": 100, "tokens_done": 50000}, ckpt_16k)
        jobs_16k = run_d5_v3_multiepoch_job(
            "XS_125k",
            "IMM-PureLM",
            "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
            101,
            dev,
            step_budgets=(1, 2),
            batch_size=2,
            grad_accum=1,
            seq_cap=64,
            eval_code_n=4,
            eval_p3_n=1,
            eval_pytrace_n=1,
            max_gen_tokens=8,
            train_limit=6,
            stage_e_ckpt=ckpt_16k,
            vocab_size=VOCAB_SIZE_E,
            tokenizer_path=DEFAULT_TOKENIZER_PUBLIC_PATH,
            skip_pg19_replay=True,
        )
        assert len(jobs_16k) == 2
        assert jobs_16k[0]["ckpt_meta"]["stage_e_step"] == 100
        assert "/home/" not in str(jobs_16k[0]["ckpt_meta"]["ckpt_path_readonly"])


def test_stage_e_mup_l0_ff2_lr_step0() -> None:
    enforce_strict_fp32()
    dev = torch.device("cpu")
    cand = "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1"
    for tier in ("M_1M", "XL_10M", "XXL_30M"):
        mod = build_v138_model(cand, tier_name=tier, device=dev, vocab_size=VOCAB_SIZE_E, enforce_band=True)
        lr_base = float(V138_TIERS[tier]["lr_base"])
        opt_fix = build_stage_e_optimizer(mod, lr_base=lr_base, weight_decay=0.01, fix_l0_ff2_mup=True)
        ff2_w = mod.l0_rot.ff2.weight
        m_ff = float(ff2_w.shape[1]) / float(BASE_S250K_FF_ROT)
        expected_lr = lr_base / m_ff
        actual_lr = None
        for grp in opt_fix.param_groups:
            if any(p is ff2_w for p in grp["params"]):
                actual_lr = float(grp["lr"])
                break
        assert actual_lr is not None
        assert abs(actual_lr - expected_lr) < 1e-12, f"{tier}: got {actual_lr} != {expected_lr}"

        opt_nofix = build_stage_e_optimizer(mod, lr_base=lr_base, weight_decay=0.01, fix_l0_ff2_mup=False)
        nofix_lr = None
        for grp in opt_nofix.param_groups:
            if any(p is ff2_w for p in grp["params"]):
                nofix_lr = float(grp["lr"])
                break
        expected_nofix_lr = lr_base * (64.0 / float(mod.d_model))
        assert nofix_lr is not None and abs(nofix_lr - expected_nofix_lr) < 1e-12
        assert abs(actual_lr - nofix_lr) > 1e-9


def test_stage_e_nonblocking_milestones_and_readout_polling() -> None:
    enforce_strict_fp32()
    assert _milestone_ckpt_filename(50_000_000) == "ckpt_50M.pt"
    assert _milestone_ckpt_filename(100_000_000) == "ckpt_100M.pt"

    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td) / "stage_e_run"
        res = run_single_job(
            job_id="S_250k__IMM-PureLM__s101",
            candidate="arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
            arm_name="IMM-PureLM",
            tier_name="S_250k",
            seed=101,
            device_str="cpu",
            total_steps=4,
            ckpt_every=2,
            resume=False,
            corpus_dir=DEFAULT_STAGE_E_CORPUS_DIR,
            e2_dir=DEFAULT_E2_DIR,
            tok_path=DEFAULT_TOKENIZER_PUBLIC_PATH,
            run_dir=run_dir,
            seq_len_override=16,
            micro_batch_override=2,
            grad_accum_override=1,
            skip_e2_eval=True,
            milestone_tokens=(64, 96),
        )
        assert int(res["tokens_done"]) == 128
        assert res["milestones_saved"] == ["ckpt_64.pt", "ckpt_96.pt"]
        ckpt_dir = run_dir / "jobs" / "S_250k__IMM-PureLM__s101" / "ckpts"
        assert (ckpt_dir / "ckpt_64.pt").exists()
        assert (ckpt_dir / "ckpt_96.pt").exists()
        assert (ckpt_dir / "ckpt_latest.pt").exists()

        # Verify milestone ckpt is readable & has exact step/tokens_done without pausing training
        ck64 = torch.load(ckpt_dir / "ckpt_64.pt", map_location="cpu", weights_only=False)
        ck96 = torch.load(ckpt_dir / "ckpt_96.pt", map_location="cpu", weights_only=False)
        assert int(ck64["tokens_done"]) == 64 and int(ck64["step"]) == 2
        assert int(ck96["tokens_done"]) == 96 and int(ck96["step"]) == 3

        # Verify Stage-E2 polling & fallback logic
        xl_dir = run_dir / "jobs" / "XL_10M__IMM-PureLM__s101"
        (xl_dir / "ckpts").mkdir(parents=True, exist_ok=True)
        torch.save({"model": {}, "step": 6104, "tokens_done": 50_003_328}, xl_dir / "ckpts" / "ckpt_50M.pt")
        p50, fb50 = poll_for_stage_e_checkpoint(
            run_dir, "XL_10M", "IMM-PureLM", 101, preferred_ckpt_name="ckpt_50M.pt", poll_milestone_min=0.05
        )
        assert p50.name == "ckpt_50M.pt" and fb50 is False

        # Fallback to ckpt_latest.pt when 200M finished and ckpt_50M.pt is absent
        (xl_dir / "ckpts" / "ckpt_50M.pt").unlink()
        torch.save({"model": {}, "step": 24415, "tokens_done": 200_007_680}, xl_dir / "ckpts" / "ckpt_latest.pt")
        (xl_dir / "result.json").write_text(json.dumps({"total_steps": 24415}), encoding="utf-8")
        plat, fblat = resolve_stage_e_checkpoint(
            run_dir, "XL_10M", "IMM-PureLM", 101, preferred_ckpt_name="ckpt_50M.pt", fallback_to_latest_if_done=True
        )
        assert plat is not None and plat.name == "ckpt_latest.pt" and fblat is True

        # Verify Stage-E2 zero-grad ICL & SPD8 smoke on S_250k
        dev = torch.device("cpu")
        mod_s = build_v138_model(
            "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", tier_name="S_250k", device=dev, vocab_size=VOCAB_SIZE_E
        )
        codec_16k = StageE16kCodec(DEFAULT_TOKENIZER_PUBLIC_PATH)
        icl = eval_stage_e_k_shot_icl(mod_s, codec_16k, dev, smoke=True)
        spd8 = eval_stage_e_spd8_abstention(mod_s, "IMM-PureLM", codec_16k, dev, smoke=True)
        assert icl["zero_grad_enforced"] is True and "16" in icl["k_shot_curve"]
        assert spd8["zero_grad_enforced"] is True
        assert 0.0 <= float(spd8["selective_abstention_auroc_combined"]) <= 1.0


def test_stage_e_and_d_ast_zero_scaffold() -> None:
    inv_d = json.loads(INVARIANTS_D_PATH.read_text(encoding="utf-8"))
    inv_e = json.loads(INVARIANTS_E_PATH.read_text(encoding="utf-8"))
    banned = set(inv_d["banned_ast_calls"]) | set(inv_e["banned_ast_calls"]) | set(EXTRA_BANNED_AST_OPS)

    stage_d_prod_files = (
        "__init__.py",
        "pretrained_loader.py",
        "tokenizer_codec.py",
        "session_persistence.py",
        "phase_d0_equalizer.py",
        "phase_d1_kinematics.py",
        "phase_d2_d3_d4_chat.py",
        "phase_d5_code.py",
        "phase_d5_v3_multiepoch.py",
        "phase_d6_general_viability.py",
        "run_stage_d_suite.py",
        "test_d5_v3_and_stage_e_preflight.py",
    )
    stage_e_prod_files = (
        "__init__.py",
        "stage_e_corpus.py",
        "e2_evaluators.py",
        "run_stage_e_general_lm.py",
        "run_stage_e2_readout.py",
    )
    file_list = [REPO_ROOT / "python" / "imm_v1_38_stage_d" / f for f in stage_d_prod_files] + [
        REPO_ROOT / "python" / "imm_v1_38_stage_e" / f for f in stage_e_prod_files
    ]
    violations: list[str] = []
    files_checked = 0
    for fp in file_list:
        files_checked += 1
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=fp.name)
        for node in ast.walk(tree):
            ln = getattr(node, "lineno", 0)
            if isinstance(node, ast.Attribute) and node.attr in banned:
                violations.append(f"{fp.name}:{ln} .{node.attr}")
            elif isinstance(node, ast.Name) and node.id in banned:
                violations.append(f"{fp.name}:{ln} {node.id}")
    assert files_checked == len(file_list)
    assert len(violations) == 0, f"AST scaffold violations found: {violations}"


def test_stage_e_code_contamination_audit() -> None:
    audit = run_stage_e_code_contamination_audit()
    assert audit["passed"] is True, f"Contamination hits found: {audit['contamination_examples']}"
    assert int(audit["exact_or_13gram_contamination_hits"]) == 0
    assert int(audit["test_problems_checked"]) == 582
    receipt_txt = (PUBLIC_STAGE_E_DIR / "stage_e_preflight_contamination_audit.json").read_text(encoding="utf-8")
    assert "/home/" not in receipt_txt
    assert SIGNED_BY_MODEL in receipt_txt


def main() -> int:
    tests = [
        test_stage_e_and_d_ast_zero_scaffold,
        test_stage_e_mup_l0_ff2_lr_step0,
        test_d5_v3_hyperparams_unfiltered_and_metrics,
        test_stage_e_nonblocking_milestones_and_readout_polling,
        test_stage_e_code_contamination_audit,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} D5_V3 + STAGE-E PREFLIGHT TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
