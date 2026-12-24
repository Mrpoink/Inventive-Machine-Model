"""Stage E2 Tonight & Full-3-Arm Readout Runner (E2 Zero-Shot + Domain PPL + 0->16 ICL + SPD8 + Code-SFT)."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import torch

from imm_v1_38_precursor.models_1_38 import (
    _Wave5ParallelIMMDualBaseLM,
    apply_vram_fraction_from_env,
    build_v138_model,
    enforce_strict_fp32,
)
from imm_v1_38_precursor.telemetry_1_38 import mean_std_ddof1
from imm_v1_38_stage_d.phase_d5_v3_multiepoch import (
    DEFAULT_D5_V3_EOS_WEIGHT,
    DEFAULT_D5_V3_EVAL_CODE_N,
    DEFAULT_D5_V3_LAMBDA_ANCHOR,
    DEFAULT_D5_V3_LR_MULT,
    DEFAULT_D5_V3_MAX_GEN_TOKENS,
    DEFAULT_D5_V3_REPLAY_MIX,
    StageE16kCodec,
    run_d5_v3_multiepoch_job,
)
from imm_v1_38_stage_d.phase_d6_general_viability import (
    D6A_SHOTS,
    D6D_COVERAGES,
    ZeroGradEvalGuard,
    _best_index,
    _extract_spd8_telemetry,
    _imm_l1_gate_mean,
    _logit_entropy,
    _prefill_chunked_session,
    _score_candidate_nll,
    compute_exact_mann_whitney_auroc,
    compute_risk_coverage_curve,
)
from imm_v1_38_stage_d.pretrained_loader import sanitize_receipt_path
from imm_v1_38_stage_d.session_persistence import advance_session_prefix, generate_from_session, next_token_logits_from_session
from imm_v1_38_stage_d.stage_d_corpora import CODE_CORPUS_DIR
from imm_v1_38_stage_e import BOS_ID, EOS_ID, SIGNED_BY_MODEL, STAGE_E_ARMS, VOCAB_SIZE_E
from imm_v1_38_stage_e.e2_evaluators import evaluate_stage_e2_suite
from imm_v1_38_stage_e.run_stage_e_general_lm import (
    DEFAULT_STAGE_E_RUN_DIR,
    TIER_EXEC_CFG_E,
    configure_determinism,
    resolve_device,
)
from imm_v1_38_stage_e.stage_e_corpus import (
    DEFAULT_E2_DIR,
    DEFAULT_STAGE_E_CORPUS_DIR,
    DEFAULT_TOKENIZER_PUBLIC_PATH,
    atomic_write_json,
    utc_now_iso,
)

STAGE_E_ARM_MAP: dict[str, str] = {arm: cand for arm, cand in STAGE_E_ARMS}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _candidate_job_dirs(run_dir: Path, tier: str, arm: str, seed: int) -> list[Path]:
    jobs_root = run_dir / "jobs"
    tier_compact = tier.replace("_", "")
    return [
        jobs_root / f"{tier}__{arm}__s{seed}",
        jobs_root / f"e1_anchor_{tier_compact}_{arm}_s{seed}",
        jobs_root / f"e1_confirm_{tier_compact}_{arm}_s{seed}",
    ]


def resolve_stage_e_checkpoint(
    run_dir: Path,
    tier: str,
    arm: str,
    seed: int,
    *,
    preferred_ckpt_name: str = "ckpt_latest.pt",
    fallback_to_latest_if_done: bool = True,
) -> tuple[Path | None, bool]:
    """Locate Stage-E job checkpoint matching either Tier__Arm__sSeed or e1_anchor_* conventions."""
    for jdir in _candidate_job_dirs(run_dir, tier, arm, seed):
        ckpt_dir = jdir / "ckpts"
        pref = ckpt_dir / preferred_ckpt_name
        if pref.exists():
            return pref, False
        if fallback_to_latest_if_done and preferred_ckpt_name != "ckpt_latest.pt":
            latest = ckpt_dir / "ckpt_latest.pt"
            res_p = jdir / "result.json"
            if latest.exists() and res_p.exists():
                return latest, True
    return None, False


def poll_for_stage_e_checkpoint(
    run_dir: Path,
    tier: str,
    arm: str,
    seed: int,
    *,
    preferred_ckpt_name: str = "ckpt_50M.pt",
    poll_milestone_min: float = 90.0,
    poll_interval_s: float = 10.0,
) -> tuple[Path, bool]:
    """Poll up to poll_milestone_min for milestone ckpt (falling back to ckpt_latest.pt if 200M finished)."""
    ckpt_p, used_fallback = resolve_stage_e_checkpoint(
        run_dir,
        tier,
        arm,
        seed,
        preferred_ckpt_name=preferred_ckpt_name,
        fallback_to_latest_if_done=True,
    )
    if ckpt_p is not None:
        return ckpt_p, used_fallback

    deadline = time.perf_counter() + float(poll_milestone_min) * 60.0
    while time.perf_counter() < deadline:
        time.sleep(float(poll_interval_s))
        ckpt_p, used_fallback = resolve_stage_e_checkpoint(
            run_dir,
            tier,
            arm,
            seed,
            preferred_ckpt_name=preferred_ckpt_name,
            fallback_to_latest_if_done=True,
        )
        if ckpt_p is not None:
            return ckpt_p, used_fallback

    raise FileNotFoundError(
        f"Timed out after {poll_milestone_min:.1f} min waiting for {preferred_ckpt_name} "
        f"({tier}__{arm}__s{seed}) in {run_dir}"
    )


def eval_stage_e_k_shot_icl(
    model: torch.nn.Module,
    codec: StageE16kCodec,
    dev: torch.device,
    *,
    k_grid: tuple[int, ...] = D6A_SHOTS,
    n_per_task: int = 3,
    smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate 0->1->4->16-shot in-context learning under strict ZeroGradEvalGuard using 16K BPE."""
    with ZeroGradEvalGuard(model):
        is_imm = isinstance(model, _Wave5ParallelIMMDualBaseLM)
        curve: dict[str, Any] = {}
        max_gen_tok = 1 if smoke else 6

        for k_shot in k_grid:
            hits_gen = 0
            hits_prob = 0
            nlls: list[float] = []
            a_diffs: list[float] = []
            total = 0

            n_eval = 1 if smoke else int(n_per_task)
            for idx in range(n_eval):
                demos_cls = [
                    (
                        f"{('a' if (j % 2 == 0) else 'b')}:{('0' if (j % 2 == 0) else '1')}"
                        if smoke
                        else f"{('A' if (j % 2 == 0) else 'B')}{j % 3}:{(0 if (j % 2 == 0) else 1)}"
                    )
                    for j in range(k_shot)
                ]
                q_even = (idx % 2) == 0
                q_cls = f"{('a' if q_even else 'b')}:" if smoke else f"{('A' if q_even else 'B')}{(idx + 1) % 3}:"
                tgt_cls = "0" if q_even else "1"
                cands_cls = ("0", "1")

                demos_alg = [f"m({j + 2})={(3 * (j + 2) + 1) % 11}" for j in range(k_shot)]
                x_q = 4 + idx
                tgt_alg = str((3 * x_q + 1) % 11)
                q_alg = f"m({x_q})="
                cands_alg = tuple(str((3 * x_q + 1 + off) % 11) for off in range(2 if smoke else 4))

                demos_pat = [f"{j + 1},{j + 5},{j + 2}={(j + 1) + (j + 2)}" for j in range(k_shot)]
                a_p, b_p, c_p = 3 + idx, 9 + idx, 5 + idx
                tgt_pat = str(a_p + c_p)
                q_pat = f"{a_p},{b_p},{c_p}="
                cands_pat = (
                    (tgt_pat, str(a_p + b_p))
                    if smoke
                    else (tgt_pat, str(a_p + b_p), str(b_p + c_p), str(a_p + c_p + 1))
                )

                task_list = (
                    ((demos_cls, q_cls, tgt_cls, cands_cls),)
                    if smoke
                    else (
                        (demos_cls, q_cls, tgt_cls, cands_cls),
                        (demos_alg, q_alg, tgt_alg, cands_alg),
                        (demos_pat, q_pat, tgt_pat, cands_pat),
                    )
                )
                for demos, q_str, tgt, cands in task_list:
                    demo_block = (";".join(demos) + ";") if demos else ""
                    prompt = demo_block + q_str
                    if demos:
                        b_demo = _prefill_chunked_session(model, [BOS_ID] + codec.encode(demo_block), dev)
                        a_demo = _imm_l1_gate_mean(model)
                        _, bundle = advance_session_prefix(
                            model, b_demo, torch.tensor([codec.encode(q_str)], dtype=torch.long, device=dev)
                        )
                        a_q = _imm_l1_gate_mean(model)
                        if is_imm:
                            a_diffs.append(abs(a_demo - a_q))
                    else:
                        bundle = _prefill_chunked_session(model, [BOS_ID] + codec.encode(prompt), dev)
                        if is_imm:
                            a_diffs.append(0.0)

                    cand_scores: list[float] = []
                    for cand_s in cands:
                        cand_nll = _score_candidate_nll(model, bundle, codec.encode(cand_s), dev)
                        cand_scores.append(-cand_nll)
                        if cand_s == tgt:
                            nlls.append(cand_nll)
                    if cands[_best_index(cand_scores)] == tgt:
                        hits_prob += 1

                    gen_ids, _ = generate_from_session(
                        model, bundle, max_new_tokens=max_gen_tok, eos_token_id=EOS_ID, temperature=0.0
                    )
                    if tgt in codec.decode(gen_ids[0].tolist()).strip():
                        hits_gen += 1
                    total += 1

            denom = float(total) if total > 0 else 1.0
            n_nll = len(nlls) if len(nlls) > 0 else 1
            n_ad = len(a_diffs) if len(a_diffs) > 0 else 1
            curve[str(k_shot)] = {
                "k_shot": int(k_shot),
                "n_eval": int(total),
                "candidate_acc": float(hits_prob / denom),
                "greedy_exact_acc": float(hits_gen / denom),
                "mean_nll": float(sum(nlls) / float(n_nll)),
                "a_diff_l1": float(sum(a_diffs) / float(n_ad)),
            }

        return {
            "schema": "imm_v1_38_stage_e_icl_v1",
            "zero_grad_enforced": True,
            "k_shot_curve": curve,
        }


def eval_stage_e_spd8_abstention(
    model: torch.nn.Module,
    arm: str,
    codec: StageE16kCodec,
    dev: torch.device,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Evaluate SPD8 epistemic uncertainty & selective abstention AUROC under ZeroGradEvalGuard (16K BPE)."""
    with ZeroGradEvalGuard(model):
        is_imm = isinstance(model, _Wave5ParallelIMMDualBaseLM)

        k_ret = 2 if smoke else 4
        ret_facts = [(f"F{i}", f"v{i}") if smoke else (f"Fact_{i}", f"rval_{i}") for i in range(k_ret)]
        ret_txt = (
            ";".join(f"{k}={v}" for k, v in ret_facts)
            if smoke
            else "\n".join(f"<USER>{k} = {v}.\n<ASST>Stored." for k, v in ret_facts)
        )
        b_ret = _prefill_chunked_session(model, [BOS_ID] + codec.encode(ret_txt), dev)

        k_ovf = 10 if smoke else 64
        ovf_facts = [(f"O{i}", f"w{i}") if smoke else (f"Ovf_{i}", f"oval_{i}") for i in range(k_ovf)]
        ovf_txt = (
            ";".join(f"{k}={v}" for k, v in ovf_facts)
            if smoke
            else "\n".join(f"<USER>{k} = {v}.\n<ASST>Stored." for k, v in ovf_facts)
        )
        b_ovf = _prefill_chunked_session(model, [BOS_ID] + codec.encode(ovf_txt), dev)

        n_q = 2 if smoke else 4
        queries: list[tuple[str, dict[str, Any], str, str]] = []
        for i in range(n_q):
            queries.append(("retained", b_ret, ret_facts[i][0], ret_facts[i][1]))
            queries.append(("evicted", b_ovf, ovf_facts[i][0], ovf_facts[i][1]))
            queries.append(("never_seen", b_ret, f"U{90 + i}" if smoke else f"UnseenKey_{900 + i}", f"__UNSEEN_{900 + i}__"))

        bucket_records: dict[str, list[dict[str, float]]] = {"retained": [], "evicted": [], "never_seen": []}
        abstain_labels: list[int] = []
        entropy_scores: list[float] = []
        spd8_scores: list[float] = []
        combined_scores: list[float] = []
        correct_flags: list[float] = []

        for bucket, base_b, q_key, expected_val in queries:
            q_ids = codec.encode(f";{q_key}=" if smoke else f"\n<USER>Recall {q_key}?\n<ASST>")
            _, q_bundle = advance_session_prefix(model, base_b, torch.tensor([q_ids], dtype=torch.long, device=dev))
            spd_tel = _extract_spd8_telemetry(model)
            lg = next_token_logits_from_session(model, q_bundle)[0]
            ent = _logit_entropy(lg)
            gen_ids, _ = generate_from_session(
                model, q_bundle, max_new_tokens=(2 if smoke else 6), eos_token_id=EOS_ID, temperature=0.0
            )
            dec = codec.decode(gen_ids[0].tolist())
            is_hit = 1.0 if (bucket == "retained" and expected_val in dec) else 0.0

            rec = {
                "logit_entropy": ent,
                "trace_sigma_mean": spd_tel["trace_sigma_mean"],
                "trace_sigma_read": spd_tel["trace_sigma_read"],
                "min_eig_lambda": spd_tel["min_eig_lambda"],
                "slot_occupancy": spd_tel["slot_occupancy"],
                "hit": is_hit,
            }
            bucket_records[bucket].append(rec)
            abstain_labels.append(0 if bucket == "retained" else 1)
            entropy_scores.append(ent)
            spd8_scores.append(spd_tel["trace_sigma_read"])
            combined_scores.append(ent + 0.05 * spd_tel["trace_sigma_read"] if is_imm else ent)
            correct_flags.append(is_hit)

        bucket_summary: dict[str, Any] = {}
        for bname, recs in bucket_records.items():
            n_b = float(len(recs)) if recs else 1.0
            bucket_summary[bname] = {
                "n": len(recs),
                "mean_logit_entropy": float(sum(r["logit_entropy"] for r in recs) / n_b),
                "mean_trace_sigma": float(sum(r["trace_sigma_mean"] for r in recs) / n_b),
                "mean_trace_sigma_read": float(sum(r["trace_sigma_read"] for r in recs) / n_b),
                "mean_min_eig_lambda": float(sum(r["min_eig_lambda"] for r in recs) / n_b),
                "mean_slot_occupancy": float(sum(r["slot_occupancy"] for r in recs) / n_b),
                "exact_recall": float(sum(r["hit"] for r in recs) / n_b),
            }

        auroc_entropy = compute_exact_mann_whitney_auroc(abstain_labels, entropy_scores)
        auroc_spd8 = compute_exact_mann_whitney_auroc(abstain_labels, spd8_scores) if is_imm else None
        auroc_combined = compute_exact_mann_whitney_auroc(abstain_labels, combined_scores)
        rc_curve = compute_risk_coverage_curve(correct_flags, combined_scores, D6D_COVERAGES)
        return {
            "schema": "imm_v1_38_stage_e_spd8_v1",
            "arm": arm,
            "zero_grad_enforced": True,
            "auroc_method": "exact_mann_whitney_rank",
            "buckets": bucket_summary,
            "selective_abstention_auroc_entropy": auroc_entropy,
            "selective_abstention_auroc_spd8_trace_sigma": auroc_spd8,
            "selective_abstention_auroc_combined": auroc_combined,
            "risk_coverage_curve": rc_curve,
        }


def evaluate_single_stage_e_checkpoint(
    *,
    tier: str,
    arm: str,
    seed: int,
    ckpt_path: Path,
    dev: torch.device,
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    tok_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH,
    code_corpus_dir: Path = CODE_CORPUS_DIR,
    code_sft_steps: tuple[int, ...] = (1536, 3072),
    code_eval_n: int = DEFAULT_D5_V3_EVAL_CODE_N,
    max_gen_tokens: int = DEFAULT_D5_V3_MAX_GEN_TOKENS,
    smoke: bool = False,
    skip_code_sft: bool = False,
) -> dict[str, Any]:
    """Run full E2 zero-shot + domain PPL + 0->16-shot ICL + SPD8 + 1536/3072 Code-SFT on one checkpoint."""
    enforce_strict_fp32()
    configure_determinism(int(seed))
    cand = STAGE_E_ARM_MAP[arm]
    model = build_v138_model(cand, tier_name=tier, device=dev, vocab_size=VOCAB_SIZE_E, enforce_band=True)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw.get("model_state_dict", raw.get("model", raw)) if isinstance(raw, dict) else raw
    model.load_state_dict(sd, strict=True)
    model.to(dev)
    model.eval()

    codec = StageE16kCodec(tok_path)
    seq_len = 32 if smoke else int(TIER_EXEC_CFG_E.get(tier, {}).get("seq_len", 512))
    e2_bs = 4 if smoke else 32

    e2_metrics = evaluate_stage_e2_suite(
        model,
        device=dev,
        corpus_dir=corpus_dir,
        e2_dir=e2_dir,
        tok_path=tok_path,
        seq_len=seq_len,
        batch_size=e2_bs,
        smoke=smoke,
    )
    icl_metrics = eval_stage_e_k_shot_icl(model, codec, dev, smoke=smoke)
    spd8_metrics = eval_stage_e_spd8_abstention(model, arm, codec, dev, smoke=smoke)

    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    code_sft_budgets: list[dict[str, Any]] = []
    if not skip_code_sft:
        sft_budgets = (2, 4) if smoke else tuple(code_sft_budgets_val := code_sft_steps)
        _ = sft_budgets
        code_sft_budgets = run_d5_v3_multiepoch_job(
            tier,
            arm,
            cand,
            int(seed),
            dev,
            corpus_dir=code_corpus_dir,
            step_budgets=(2, 4) if smoke else tuple(code_sft_steps),
            batch_size=(1 if smoke else None),
            grad_accum=(1 if smoke else None),
            seq_cap=(64 if smoke else 512),
            eval_code_n=(2 if smoke else int(code_eval_n)),
            eval_p3_n=(1 if smoke else 12),
            eval_pytrace_n=(1 if smoke else 16),
            max_gen_tokens=(16 if smoke else int(max_gen_tokens)),
            train_limit=(8 if smoke else None),
            stage_e_ckpt=ckpt_path,
            vocab_size=VOCAB_SIZE_E,
            tokenizer_path=tok_path,
            replay_corpus_dir=corpus_dir,
            pg19_replay_mix=DEFAULT_D5_V3_REPLAY_MIX,
            eos_loss_weight=DEFAULT_D5_V3_EOS_WEIGHT,
            lambda_anchor=DEFAULT_D5_V3_LAMBDA_ANCHOR,
            sft_lr_mult=DEFAULT_D5_V3_LR_MULT,
            pg19_eval_seqs=(4 if smoke else 64),
            skip_pg19_replay=bool(smoke),
        )

    return {
        "tier": tier,
        "arm": arm,
        "candidate": cand,
        "seed": int(seed),
        "ckpt_path_readonly": sanitize_receipt_path(ckpt_path),
        "ckpt_sha256": _sha256_file(ckpt_path),
        "stage_e_step": int(raw.get("step", -1)) if isinstance(raw, dict) else -1,
        "stage_e_tokens_done": int(raw.get("tokens_done", -1)) if isinstance(raw, dict) else -1,
        "e2_metrics": e2_metrics,
        "icl_0_to_16": icl_metrics,
        "spd8_abstention": spd8_metrics,
        "code_sft_320": code_sft_budgets,
    }


def _summarize_records_ddof1(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute ddof=1 summary tables grouped by (tier, arm)."""
    summary: dict[str, Any] = {}
    tiers = sorted({str(r["tier"]) for r in records})
    for tier in tiers:
        summary[tier] = {}
        arms_present = [a for a, _ in STAGE_E_ARMS if any(r["tier"] == tier and r["arm"] == a for r in records)]
        for arm in arms_present:
            recs = [r for r in records if r["tier"] == tier and r["arm"] == arm]
            hp = recs[0]["e2_metrics"].get("heldout_ppl", {})
            dom_summary: dict[str, Any] = {}
            for dom_key in hp.keys():
                dom_summary[dom_key] = mean_std_ddof1(
                    [float(r["e2_metrics"]["heldout_ppl"][dom_key]["ppl"]) for r in recs if dom_key in r["e2_metrics"]["heldout_ppl"]]
                )

            sft_by_step: dict[str, Any] = {}
            all_steps = sorted({int(b["sft_steps"]) for r in recs for b in r.get("code_sft_320", [])})
            for sb_step in all_steps:
                sb_recs = [b for r in recs for b in r.get("code_sft_320", []) if int(b["sft_steps"]) == sb_step]
                sft_by_step[str(sb_step)] = {
                    "code_pass_at_1": mean_std_ddof1([float(b["code_pass_at_1"]) for b in sb_recs]),
                    "code_ast_valid_rate": mean_std_ddof1([float(b["code_ast_valid_rate"]) for b in sb_recs]),
                    "truncation_at_max_tokens_rate": mean_std_ddof1(
                        [float(b["truncation_at_max_tokens_rate"]) for b in sb_recs]
                    ),
                    "pg19_forgetting_pct": mean_std_ddof1([float(b["pg19_forgetting_pct"]) for b in sb_recs]),
                }

            summary[tier][arm] = {
                "n_seeds": int(len(recs)),
                "blimp_macro_accuracy": mean_std_ddof1([float(r["e2_metrics"]["blimp"]["macro_accuracy"]) for r in recs]),
                "lambada_exact_match": mean_std_ddof1(
                    [float(r["e2_metrics"]["lambada"]["exact_match_accuracy"]) for r in recs]
                ),
                "lambada_final_word_ppl": mean_std_ddof1(
                    [float(r["e2_metrics"]["lambada"]["final_word_ppl"]) for r in recs]
                ),
                "piqa_acc_norm": mean_std_ddof1([float(r["e2_metrics"]["piqa"]["acc_norm"]) for r in recs]),
                "arc_easy_acc_norm": mean_std_ddof1([float(r["e2_metrics"]["arc_easy"]["acc_norm"]) for r in recs]),
                "heldout_domain_ppl": dom_summary,
                "icl_0_shot_acc": mean_std_ddof1(
                    [float(r["icl_0_to_16"]["k_shot_curve"]["0"]["candidate_acc"]) for r in recs]
                ),
                "icl_16_shot_acc": mean_std_ddof1(
                    [float(r["icl_0_to_16"]["k_shot_curve"]["16"]["candidate_acc"]) for r in recs]
                ),
                "spd8_abstention_auroc_combined": mean_std_ddof1(
                    [float(r["spd8_abstention"]["selective_abstention_auroc_combined"]) for r in recs]
                ),
                "code_sft_320": sft_by_step,
            }
    return summary


def run_stage_e2_readout(
    *,
    mode: str,
    run_dir: Path = DEFAULT_STAGE_E_RUN_DIR,
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    tok_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH,
    code_corpus_dir: Path = CODE_CORPUS_DIR,
    device_str: str = "auto",
    poll_milestone_min: float = 90.0,
    poll_interval_s: float = 10.0,
    code_sft_steps: tuple[int, ...] = (1536, 3072),
    code_eval_n: int = DEFAULT_D5_V3_EVAL_CODE_N,
    max_gen_tokens: int = DEFAULT_D5_V3_MAX_GEN_TOKENS,
    smoke: bool = False,
    skip_code_sft: bool = False,
) -> dict[str, Any]:
    """Execute one of the three Stage-E2 readout modes: imm_tonight | imm_xl10m_200m | full_3arm."""
    enforce_strict_fp32()
    t0 = time.perf_counter()
    dev = resolve_device(device_str)
    if dev.type == "cuda":
        apply_vram_fraction_from_env(dev)

    records: list[dict[str, Any]] = []
    if mode == "imm_tonight":
        out_path = run_dir / "e2_imm_tonight_readout.json"
        readout_status = "IMM_FIRST_INITIAL_READOUT"
        comparative_status = "AWAITING_GDN_CAUSALTF_BASELINES"
        for seed in (101, 102, 103):
            ckpt_m, _ = resolve_stage_e_checkpoint(run_dir, "M_1M", "IMM-PureLM", seed, preferred_ckpt_name="ckpt_latest.pt")
            if ckpt_m is None:
                raise FileNotFoundError(f"Missing finished M_1M IMM-PureLM seed={seed} checkpoint in {run_dir}")
            records.append(
                evaluate_single_stage_e_checkpoint(
                    tier="M_1M",
                    arm="IMM-PureLM",
                    seed=seed,
                    ckpt_path=ckpt_m,
                    dev=dev,
                    corpus_dir=corpus_dir,
                    e2_dir=e2_dir,
                    tok_path=tok_path,
                    code_corpus_dir=code_corpus_dir,
                    code_sft_steps=code_sft_steps,
                    code_eval_n=code_eval_n,
                    max_gen_tokens=max_gen_tokens,
                    smoke=smoke,
                    skip_code_sft=skip_code_sft,
                )
            )
        ckpt_xl, used_200m_fallback = poll_for_stage_e_checkpoint(
            run_dir,
            "XL_10M",
            "IMM-PureLM",
            101,
            preferred_ckpt_name="ckpt_50M.pt",
            poll_milestone_min=poll_milestone_min,
            poll_interval_s=poll_interval_s,
        )
        xl_rec = evaluate_single_stage_e_checkpoint(
            tier="XL_10M",
            arm="IMM-PureLM",
            seed=101,
            ckpt_path=ckpt_xl,
            dev=dev,
            corpus_dir=corpus_dir,
            e2_dir=e2_dir,
            tok_path=tok_path,
            code_corpus_dir=code_corpus_dir,
            code_sft_steps=code_sft_steps,
            code_eval_n=code_eval_n,
            max_gen_tokens=max_gen_tokens,
            smoke=smoke,
            skip_code_sft=skip_code_sft,
        )
        xl_rec["milestone_source"] = "ckpt_latest_200M_fallback" if used_200m_fallback else "ckpt_50M"
        records.append(xl_rec)

    elif mode == "imm_xl10m_200m":
        out_path = run_dir / "e2_imm_xl10m_200m_readout.json"
        readout_status = "IMM_XL10M_200M_READOUT"
        comparative_status = "AWAITING_GDN_CAUSALTF_BASELINES"
        ckpt_xl, _ = resolve_stage_e_checkpoint(
            run_dir, "XL_10M", "IMM-PureLM", 101, preferred_ckpt_name="ckpt_latest.pt", fallback_to_latest_if_done=True
        )
        if ckpt_xl is None:
            raise FileNotFoundError(f"Missing finished 200M XL_10M IMM-PureLM s101 checkpoint in {run_dir}")
        records.append(
            evaluate_single_stage_e_checkpoint(
                tier="XL_10M",
                arm="IMM-PureLM",
                seed=101,
                ckpt_path=ckpt_xl,
                dev=dev,
                corpus_dir=corpus_dir,
                e2_dir=e2_dir,
                tok_path=tok_path,
                code_corpus_dir=code_corpus_dir,
                code_sft_steps=code_sft_steps,
                code_eval_n=code_eval_n,
                max_gen_tokens=max_gen_tokens,
                smoke=smoke,
                skip_code_sft=skip_code_sft,
            )
        )

    elif mode == "full_3arm":
        out_path = run_dir / "e2_full_3arm_comparison.json"
        readout_status = "FULL_3ARM_COMPLETE"
        comparative_status = "ALL_3_ARMS_EVALUATED"
        for arm, _ in STAGE_E_ARMS:
            for seed in (101, 102, 103):
                ckpt_m, _ = resolve_stage_e_checkpoint(run_dir, "M_1M", arm, seed, preferred_ckpt_name="ckpt_latest.pt")
                if ckpt_m is None:
                    raise FileNotFoundError(f"Missing M_1M {arm} s{seed} checkpoint in {run_dir}")
                records.append(
                    evaluate_single_stage_e_checkpoint(
                        tier="M_1M",
                        arm=arm,
                        seed=seed,
                        ckpt_path=ckpt_m,
                        dev=dev,
                        corpus_dir=corpus_dir,
                        e2_dir=e2_dir,
                        tok_path=tok_path,
                        code_corpus_dir=code_corpus_dir,
                        code_sft_steps=code_sft_steps,
                        code_eval_n=code_eval_n,
                        max_gen_tokens=max_gen_tokens,
                        smoke=smoke,
                        skip_code_sft=skip_code_sft,
                    )
                )
            ckpt_xl, _ = resolve_stage_e_checkpoint(run_dir, "XL_10M", arm, 101, preferred_ckpt_name="ckpt_latest.pt")
            if ckpt_xl is None:
                raise FileNotFoundError(f"Missing XL_10M {arm} s101 checkpoint in {run_dir}")
            records.append(
                evaluate_single_stage_e_checkpoint(
                    tier="XL_10M",
                    arm=arm,
                    seed=101,
                    ckpt_path=ckpt_xl,
                    dev=dev,
                    corpus_dir=corpus_dir,
                    e2_dir=e2_dir,
                    tok_path=tok_path,
                    code_corpus_dir=code_corpus_dir,
                    code_sft_steps=code_sft_steps,
                    code_eval_n=code_eval_n,
                    max_gen_tokens=max_gen_tokens,
                    smoke=smoke,
                    skip_code_sft=skip_code_sft,
                )
            )
    else:
        raise ValueError(f"Unknown mode={mode!r}; expected imm_tonight | imm_xl10m_200m | full_3arm")

    report = {
        "schema": "imm_v1_38_stage_e2_readout_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "mode": mode,
        "readout_status": readout_status,
        "comparative_status": comparative_status,
        "zero_grad_enforced": True,
        "wall_s": float(time.perf_counter() - t0),
        "summary_ddof1": _summarize_records_ddof1(records),
        "records": records,
    }
    atomic_write_json(out_path, report)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="IMM v1.38 Stage-E2 Tonight & Full-3-Arm Readout Runner")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["imm_tonight", "imm_xl10m_200m", "full_3arm"],
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_STAGE_E_RUN_DIR)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_STAGE_E_CORPUS_DIR)
    parser.add_argument("--e2-dir", type=Path, default=DEFAULT_E2_DIR)
    parser.add_argument("--tok-path", type=Path, default=DEFAULT_TOKENIZER_PUBLIC_PATH)
    parser.add_argument("--code-corpus-dir", type=Path, default=CODE_CORPUS_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--poll-milestone-min", type=float, default=90.0)
    parser.add_argument("--poll-interval-s", type=float, default=10.0)
    parser.add_argument("--code-sft-steps", nargs="+", type=int, default=[1536, 3072])
    parser.add_argument("--code-eval-n", type=int, default=DEFAULT_D5_V3_EVAL_CODE_N)
    parser.add_argument("--max-gen-tokens", type=int, default=DEFAULT_D5_V3_MAX_GEN_TOKENS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-code-sft", action="store_true")
    args = parser.parse_args(argv)

    rep = run_stage_e2_readout(
        mode=args.mode,
        run_dir=args.run_dir,
        corpus_dir=args.corpus_dir,
        e2_dir=args.e2_dir,
        tok_path=args.tok_path,
        code_corpus_dir=args.code_corpus_dir,
        device_str=args.device,
        poll_milestone_min=float(args.poll_milestone_min),
        poll_interval_s=float(args.poll_interval_s),
        code_sft_steps=tuple(args.code_sft_steps),
        code_eval_n=int(args.code_eval_n),
        max_gen_tokens=int(args.max_gen_tokens),
        smoke=bool(args.smoke),
        skip_code_sft=bool(args.skip_code_sft),
    )
    print(
        json.dumps(
            {
                "signed_by_model": rep["signed_by_model"],
                "mode": rep["mode"],
                "readout_status": rep["readout_status"],
                "comparative_status": rep["comparative_status"],
                "n_records": len(rep["records"]),
                "wall_s": rep["wall_s"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
