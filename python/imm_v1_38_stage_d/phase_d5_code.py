"""Phase D5: Iso-Budget Code-SFT, Sandboxed pass@1, Code-P3-Long & PyTrace-TokenLM."""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import re
import time
from typing import Any
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.stats_utils import configure_determinism
from imm_v1_19_ext.datasets_1_19 import BOS_ID, EOS_ID, PAD_ID
from imm_v1_36_scaling.micro_pools_1_36 import compute_aux_mse_v136, compute_beta_sparsity_loss_v136
from imm_v1_38_precursor.models_1_38 import V138_TIERS, build_v138_model, enforce_strict_fp32
from imm_v1_38_precursor.run_multiday_pure_lm_campaign import (
    CAMPAIGN_ARMS,
    PG19_CORPUS_DIR,
    TIER_EXEC_CFG,
    _eval_pg19_split,
    _load_pg19_memmaps,
    _sample_pg19_batch,
)
from imm_v1_38_precursor.telemetry_1_38 import mean_std_ddof1
from imm_v1_38_stage_d import SIGNED_BY_MODEL
from imm_v1_38_stage_d.code_sandbox import run_python_in_sandbox
from imm_v1_38_stage_d.phase_d2_d3_d4_chat import (
    _compute_l2_anchor_loss,
    _load_chat_jsonl,
    _prepare_chat_tensors,
    _sft_lr_multiplier,
    _weighted_masked_sft_ce,
    evaluate_bad_result_rules,
)
from imm_v1_38_stage_d.pretrained_loader import (
    STAGE_B_DIR,
    atomic_write_json,
    load_pretrained_stage_c_checkpoint,
)
from imm_v1_38_stage_d.session_persistence import (
    advance_session_prefix,
    build_stage_d_optimizer,
    generate_from_session,
    init_session_state,
)
from imm_v1_38_stage_d.stage_d_corpora import CHAT_CORPUS_DIR, CODE_CORPUS_DIR
from imm_v1_38_stage_d.tokenizer_codec import StageDTokenizerCodec

_SUBSTANTIVE_LEAF_STMTS = (
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Yield,
    ast.YieldFrom,
    ast.Raise,
    ast.Delete,
    ast.Assert,
)

_COMPOUND_STMT_TYPES = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
)


def _has_substantive_stmt(stmts: list[ast.stmt]) -> bool:
    """Recursively verify at least one non-stub substantive Python statement exists."""
    for node in stmts:
        if isinstance(node, ast.Pass):
            continue
        if isinstance(node, ast.Expr):
            if isinstance(node.value, (ast.Call, ast.Yield, ast.YieldFrom)):
                return True
            continue
        if isinstance(node, _SUBSTANTIVE_LEAF_STMTS):
            return True
        if isinstance(node, _COMPOUND_STMT_TYPES):
            if _has_substantive_stmt(getattr(node, "body", [])):
                return True
            if _has_substantive_stmt(getattr(node, "orelse", [])):
                return True
            if _has_substantive_stmt(getattr(node, "finalbody", [])):
                return True
            for handler in getattr(node, "handlers", []):
                if _has_substantive_stmt(getattr(handler, "body", [])):
                    return True
            continue
    return False


def evaluate_python_syntax(code: str) -> dict[str, Any]:
    """Validate non-empty, parseable Python AST with at least one recursive substantive AST statement."""
    is_empty = code.strip() == ""
    if is_empty:
        return {
            "is_empty_or_whitespace": True,
            "parse_ok": False,
            "has_body": False,
            "has_substantive_stmt": False,
            "substantive_ast_valid": False,
            "error": "empty_or_whitespace",
        }
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return {
            "is_empty_or_whitespace": False,
            "parse_ok": False,
            "has_body": False,
            "has_substantive_stmt": False,
            "substantive_ast_valid": False,
            "error": f"SyntaxError: {exc}",
        }
    has_body = len(tree.body) >= 1
    has_substantive = _has_substantive_stmt(tree.body)
    return {
        "is_empty_or_whitespace": False,
        "parse_ok": True,
        "has_body": has_body,
        "has_substantive_stmt": has_substantive,
        "substantive_ast_valid": bool(has_body and has_substantive),
        "error": "",
    }


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def align_code_prompt_signature(row: dict[str, Any]) -> list[dict[str, str]]:
    """Return copy of row['turns'] with 'def <name>(<params>):' appended when missing from prompt."""
    turns = [{"role": str(t["role"]), "content": str(t["content"])} for t in row["turns"]]
    sol = str(row.get("solution") or (turns[-1]["content"] if turns else ""))
    tests = str(row.get("tests", ""))
    prompt_txt = str(row.get("prompt", ""))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(sol, mode="exec")
    except SyntaxError:
        return turns

    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    if not defs:
        defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not defs:
        return turns

    called = [d for d in defs if re.search(rf"\b{re.escape(d.name)}\b", tests)]
    target = called[0] if called else defs[0]
    ret = f" -> {ast.unparse(target.returns)}" if target.returns is not None else ""
    sig_hdr = f"def {target.name}({ast.unparse(target.args)}){ret}:"

    if target.name not in prompt_txt:
        for t in reversed(turns):
            if t["role"].strip().lower() == "user":
                if target.name not in t["content"]:
                    t["content"] = f"{t['content']}\nUse function signature: {sig_hdr}"
                break
    return turns


def _select_concise_code_test_rows(
    all_te_rows: list[dict[str, Any]],
    codec: StageDTokenizerCodec,
    eval_code_n: int,
    max_gen_tokens: int,
) -> list[dict[str, Any]]:
    """Deterministically select concise held-out test.jsonl rows fitting within max_gen_tokens."""
    if int(eval_code_n) <= 0:
        return []
    by_cat: dict[str, list[tuple[int, int, dict[str, Any]]]] = {}
    for idx, r in enumerate(all_te_rows):
        sol_toks = len(codec.encode(r["turns"][-1]["content"])) + 1
        if sol_toks <= int(max_gen_tokens):
            cat = str(r.get("category", "default"))
            if cat not in by_cat:
                by_cat[cat] = []
            by_cat[cat].append((sol_toks, idx, r))
    for cat in by_cat:
        by_cat[cat].sort(key=lambda item: (item[0], item[1]))

    preferred = ["mbpp_python", "curated_stdlib_algo", "humaneval_python"]
    cat_order = [c for c in preferred if c in by_cat] + [c for c in by_cat if c not in preferred]
    selected: list[dict[str, Any]] = []
    pos_map: dict[str, int] = {c: 0 for c in cat_order}
    while len(selected) < int(eval_code_n):
        progressed = False
        for cat in cat_order:
            pos = pos_map[cat]
            if pos < len(by_cat[cat]):
                selected.append(by_cat[cat][pos][2])
                pos_map[cat] = pos + 1
                progressed = True
                if len(selected) >= int(eval_code_n):
                    break
        if not progressed:
            break
    if len(selected) < int(eval_code_n):
        return all_te_rows[: int(eval_code_n)]
    return selected


def run_d5_code_job(
    tier: str,
    arm: str,
    candidate: str,
    seed: int,
    dev: torch.device,
    *,
    corpus_dir: Path = CODE_CORPUS_DIR,
    chat_corpus_dir: Path = CHAT_CORPUS_DIR,
    n_steps: int = 128,
    batch_size: int = 2,
    grad_accum: int = 1,
    seq_cap: int = 512,
    eval_code_n: int = 32,
    eval_p3_n: int = 12,
    eval_pytrace_n: int = 16,
    max_gen_tokens: int = 160,
    train_limit: int | None = None,
    stageb_dir: Path | None = None,
    require_pretrained: bool = False,
    verify_ppl_tol: float = 0.05,
    pg19_replay_mix: float = 0.50,
    pg19_replay_seq_len: int = 128,
    eos_loss_weight: float = 4.0,
    lambda_anchor: float = 3e-3,
    sft_lr_mult: float = 0.15,
    joint_chat_mix: float = 0.0,
    use_grad_ckpt: bool | None = None,
    pg19_eval_seqs: int = 64,
    skip_pg19_replay: bool = False,
) -> dict[str, Any]:
    """Run iso-budget Code-SFT (+ optional Chat SFT) + PG-19 replay + L2 anchor + sandboxed pass@1 + Code-P3-Long + PyTrace-TokenLM."""
    enforce_strict_fp32()
    configure_determinism(seed)
    codec = StageDTokenizerCodec()
    pg_mms = None if skip_pg19_replay else _load_pg19_memmaps(PG19_CORPUS_DIR)

    tr_rows = _load_jsonl(corpus_dir / "train.jsonl", limit=train_limit)
    all_te_rows = _load_jsonl(corpus_dir / "test.jsonl")
    te_rows = _select_concise_code_test_rows(all_te_rows, codec, eval_code_n, max_gen_tokens)
    p3_rows = _load_jsonl(corpus_dir / "code_p3_long_eval.jsonl", limit=eval_p3_n)
    pt_rows = _load_jsonl(corpus_dir / "pytrace_tokenlm_eval.jsonl", limit=eval_pytrace_n)

    tr_data: list[tuple[torch.Tensor, torch.Tensor]] = []
    for r in tr_rows:
        aligned_turns = align_code_prompt_signature(r)
        enc = codec.encode_chat_turns(aligned_turns)
        full_ids = enc["full_ids"]
        full_mask = enc["assistant_only_loss_mask"]
        if len(full_ids) <= seq_cap:
            ids, mask = full_ids, full_mask
        else:
            asst_idxs = [idx for idx, m in enumerate(full_mask) if m]
            end_i = (asst_idxs[-1] + 1) if asst_idxs else seq_cap
            start_i = end_i - seq_cap if end_i > seq_cap else 0
            ids = full_ids[start_i:end_i]
            mask = full_mask[start_i:end_i]
        if any(mask[1:]):
            tr_data.append((torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.bool)))

    chat_tr_data: list[tuple[torch.Tensor, torch.Tensor]] = []
    if float(joint_chat_mix) > 0.0:
        chat_rows = _load_chat_jsonl("train", limit=(64 if train_limit is not None else 800), corpus_dir=chat_corpus_dir)
        chat_tr_data = _prepare_chat_tensors(chat_rows, codec, seq_cap=seq_cap, max_examples=800)

    model = build_v138_model(candidate, tier_name=tier, device=dev)
    ckpt_meta = load_pretrained_stage_c_checkpoint(
        model,
        tier,
        arm,
        seed,
        stageb_dir,
        dev,
        require_pretrained=require_pretrained,
        pg_mms=(pg_mms if require_pretrained else None),
        verify_ppl_tol=verify_ppl_tol,
        eval_n_pg19=pg19_eval_seqs,
    )
    if use_grad_ckpt is not None and hasattr(model, "use_grad_ckpt"):
        model.use_grad_ckpt = bool(use_grad_ckpt)

    with torch.no_grad():
        anchor_params = [(p, p.clone()) for p in model.parameters() if p.requires_grad]

    lr_base = float(V138_TIERS[tier]["lr_base"]) * float(sft_lr_mult)
    opt = build_stage_d_optimizer(model, lr_base=lr_base, weight_decay=0.01, fix_l0_ff2_mup=True)
    init_group_lrs = [float(g["lr"]) for g in opt.param_groups]
    is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0

    if pg_mms is not None and int(n_steps) > 1:
        if ckpt_meta is not None and ckpt_meta.get("pre_sft_val_ppl") is not None:
            pg_pre = {"ppl": float(ckpt_meta["pre_sft_val_ppl"])}
        else:
            pg_pre = _eval_pg19_split(model, pg_mms["val"], seq_len=64, n_seqs=4, batch_size=2, seed_offset=seed * 17, dev=dev)
    else:
        pg_pre = {"ppl": 1.0}

    rng = np.random.default_rng(int(seed) * 3137 + 19)
    model.train()
    losses: list[float] = []
    ga = int(grad_accum) if int(grad_accum) > 1 else 1
    for step_idx in range(int(n_steps)):
        lr_mult = _sft_lr_multiplier(step_idx, int(n_steps), warmup_frac=0.15, end_lr_ratio=0.15)
        for grp, g_lr in zip(opt.param_groups, init_group_lrs):
            grp["lr"] = float(g_lr) * lr_mult

        opt.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        for _ in range(ga):
            use_chat = bool(chat_tr_data) and (float(rng.random()) < float(joint_chat_mix))
            pool = chat_tr_data if use_chat else tr_data
            idxs = rng.integers(0, len(pool), size=int(batch_size))
            batch = [pool[int(i)] for i in idxs]
            mlen = 0
            for seq_t, _ in batch:
                if int(seq_t.shape[0]) > mlen:
                    mlen = int(seq_t.shape[0])
            inp = torch.full((int(batch_size), mlen), PAD_ID, dtype=torch.long, device=dev)
            mask = torch.zeros((int(batch_size), mlen), dtype=torch.bool, device=dev)
            for bi, (seq_t, m_t) in enumerate(batch):
                n = int(seq_t.shape[0])
                inp[bi, :n] = seq_t.to(dev)
                mask[bi, :n] = m_t.to(dev)

            lg, _ = model.forward_lm(inp)
            ce_sft = _weighted_masked_sft_ce(lg, inp, mask, eos_loss_weight=eos_loss_weight)
            aux_sft = (
                compute_aux_mse_v136(model, 0.15, 0.0) + 3.0 * compute_beta_sparsity_loss_v136(model)
                if is_imm
                else ce_sft.new_zeros(())
            )

            if pg_mms is not None and float(pg19_replay_mix) > 0.0:
                pg_xb = _sample_pg19_batch(pg_mms["train"], int(batch_size), int(pg19_replay_seq_len), rng, dev)
                pg_lg, _ = model.forward_lm(pg_xb)
                pg_pred = pg_lg[:, :-1, :].reshape(-1, pg_lg.shape[-1])
                pg_tgt = pg_xb[:, 1:].reshape(-1)
                ce_pg19 = F.cross_entropy(pg_pred, pg_tgt)
                aux_pg = (
                    compute_aux_mse_v136(model, 0.15, 0.0) + 3.0 * compute_beta_sparsity_loss_v136(model)
                    if is_imm
                    else ce_sft.new_zeros(())
                )
                mix = float(pg19_replay_mix)
                loss = (1.0 - mix) * (ce_sft + aux_sft) + mix * (ce_pg19 + aux_pg)
            else:
                loss = ce_sft + aux_sft

            loss = loss + _compute_l2_anchor_loss(anchor_params, lambda_anchor, loss)
            (loss / float(ga)).backward()
            step_loss_val += float(loss.item()) / float(ga)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(step_loss_val)

    if hasattr(model, "use_grad_ckpt"):
        model.use_grad_ckpt = False
    model.eval()
    if pg_mms is not None and int(n_steps) > 1:
        if ckpt_meta is not None and ckpt_meta.get("pre_sft_val_ppl") is not None:
            ecfg = TIER_EXEC_CFG.get(tier, {"seq_len": 512, "micro_batch": 4})
            pg_post = _eval_pg19_split(
                model,
                pg_mms["val"],
                seq_len=int(ecfg["seq_len"]),
                n_seqs=int(pg19_eval_seqs),
                batch_size=int(ecfg["micro_batch"]),
                seed_offset=int(seed) + 3001,
                dev=dev,
            )
        else:
            pg_post = _eval_pg19_split(model, pg_mms["val"], seq_len=64, n_seqs=4, batch_size=2, seed_offset=seed * 17, dev=dev)
        pg19_forgetting_pct = 100.0 * (float(pg_post["ppl"]) - float(pg_pre["ppl"])) / (float(pg_pre["ppl"]) + 1e-8)
    else:
        pg_post = {"ppl": float(pg_pre["ppl"])}
        pg19_forgetting_pct = 0.0

    ast_hits = 0
    empty_hits = 0
    pass_hits = 0
    eos_hits = 0
    with torch.no_grad():
        for ex in te_rows:
            aligned_turns = align_code_prompt_signature(ex)
            p_list = codec.encode_chat_prompt(aligned_turns[:-1], add_bos=True)
            prompt_ids = torch.tensor([p_list], dtype=torch.long, device=dev)
            out_ids = model.generate(prompt_ids, max_new_tokens=max_gen_tokens, eos_token_id=EOS_ID, temperature=0.0)
            gen_list = out_ids[0, prompt_ids.shape[1] :].tolist()
            if EOS_ID in gen_list:
                eos_hits += 1
            cand_txt = codec.decode_until_eos(gen_list)
            syn = evaluate_python_syntax(cand_txt)
            if syn["is_empty_or_whitespace"]:
                empty_hits += 1
            sb = run_python_in_sandbox(cand_txt, ex["tests"], timeout_s=2.0)
            if syn["substantive_ast_valid"] and sb["ast_valid"]:
                ast_hits += 1
            if sb["passed"]:
                pass_hits += 1

    # Code-P3-Long (8..32 turns stateful API evolution)
    p3_ast_hits = 0
    p3_empty_hits = 0
    p3_pass_hits = 0
    with torch.no_grad():
        for ex in p3_rows:
            turns = ex["turns"]
            init_ids = codec.encode_chat_turns(turns[:3], add_bos=True)["full_ids"]
            bundle = init_session_state(
                model,
                torch.tensor([init_ids], dtype=torch.long, device=dev),
            )
            t_idx = 3
            while t_idx + 1 < len(turns):
                u_ids = codec.encode_turn_delta("user", turns[t_idx]["content"], open_assistant=False)
                a_ids = codec.encode_turn_delta("assistant", turns[t_idx + 1]["content"], open_assistant=False)
                _, bundle = advance_session_prefix(
                    model, bundle, torch.tensor([u_ids + a_ids], dtype=torch.long, device=dev)
                )
                t_idx += 2
            final_q_ids = codec.encode_turn_delta("user", turns[-1]["content"], open_assistant=True)
            gen_ids, _ = generate_from_session(
                model,
                bundle,
                prompt_ids=torch.tensor([final_q_ids], dtype=torch.long, device=dev),
                max_new_tokens=max_gen_tokens,
                eos_token_id=EOS_ID,
                temperature=0.0,
            )
            cand_txt = codec.decode_until_eos(gen_ids[0].tolist())
            syn_p3 = evaluate_python_syntax(cand_txt)
            if syn_p3["is_empty_or_whitespace"]:
                p3_empty_hits += 1
            sb = run_python_in_sandbox(cand_txt, ex["tests"], timeout_s=2.0)
            if syn_p3["substantive_ast_valid"] and sb["ast_valid"]:
                p3_ast_hits += 1
            if sb["passed"]:
                p3_pass_hits += 1

    # PyTrace-TokenLM (bs=1 loop/branch/mutation trace)
    pt_exact_hits = 0
    pt_losses: list[float] = []
    with torch.no_grad():
        for ex in pt_rows:
            p_str = f"Trace final acc:\n{ex['code']}\nResult: "
            full_str = p_str + ex["expected_str"]
            p_ids = torch.tensor([[BOS_ID] + codec.encode(p_str)], dtype=torch.long, device=dev)
            f_ids = torch.tensor([[BOS_ID] + codec.encode(full_str) + [EOS_ID]], dtype=torch.long, device=dev)
            lg, _ = model.forward_lm(f_ids)
            p_len = int(p_ids.shape[1])
            ce = F.cross_entropy(lg[0, p_len - 1 : -1, :], f_ids[0, p_len:])
            pt_losses.append(float(ce.item()))
            gen = model.generate(p_ids, max_new_tokens=16, eos_token_id=EOS_ID, temperature=0.0)
            gen_str = codec.decode_until_eos(gen[0, p_len:].tolist()).strip()
            if ex["expected_str"] in gen_str:
                pt_exact_hits += 1

    n_te = len(te_rows) if len(te_rows) > 0 else 1
    n_p3 = len(p3_rows) if len(p3_rows) > 0 else 1
    n_pt = len(pt_rows) if len(pt_rows) > 0 else 1
    n_pt_l = len(pt_losses) if len(pt_losses) > 0 else 1
    pass_at_1 = float(pass_hits / float(n_te))
    code_eos_rate = float(eos_hits / float(n_te))
    del anchor_params, model, opt
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "schema": "imm_v1_38_stage_d_d5_job_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "tier": tier,
        "arm": arm,
        "seed": int(seed),
        "ckpt_meta": ckpt_meta,
        "sft_peak_lr": float(lr_base),
        "pg19_replay_mix": float(pg19_replay_mix),
        "joint_chat_mix": float(joint_chat_mix),
        "lambda_anchor": float(lambda_anchor),
        "eos_loss_weight": float(eos_loss_weight),
        "sft_steps": int(n_steps),
        "batch_size": int(batch_size),
        "grad_accum": int(ga),
        "final_loss": float(losses[-1]) if losses else 0.0,
        "pg19_pre_ppl": float(pg_pre["ppl"]),
        "pg19_post_ppl": float(pg_post["ppl"]),
        "pg19_forgetting_pct": float(pg19_forgetting_pct),
        "pg19_forgetting_ok": bool(pg19_forgetting_pct <= 15.0),
        "code_eos_rate": code_eos_rate,
        "code_eos_rate_ok": bool(code_eos_rate >= 0.85),
        "code_ast_valid_rate": float(ast_hits / float(n_te)),
        "code_empty_or_whitespace_rate": float(empty_hits / float(n_te)),
        "code_pass_at_1": pass_at_1,
        "code_p3_long_ast_rate": float(p3_ast_hits / float(n_p3)),
        "code_p3_long_empty_rate": float(p3_empty_hits / float(n_p3)),
        "code_p3_long_pass_at_1": float(p3_pass_hits / float(n_p3)),
        "pytrace_exact_match": float(pt_exact_hits / float(n_pt)),
        "pytrace_mean_nll": float(sum(pt_losses) / float(n_pt_l)),
        "bad_result_evaluation": evaluate_bad_result_rules(
            pg19_forgetting_pct=pg19_forgetting_pct,
            eos_rate=code_eos_rate,
            code_pass_at_1=pass_at_1,
        ),
    }


def run_phase_d5_v2_pretrained(
    out_dir: Path,
    dev: torch.device,
    *,
    stageb_dir: Path = STAGE_B_DIR,
    require_pretrained: bool = True,
    tiers: tuple[str, ...] = ("M_1M", "XL_10M", "XXL_30M"),
    seeds: tuple[int, ...] = (101, 102, 103),
) -> dict[str, Any]:
    """Execute pretrained-strict Phase D5_v2 joint Code+Chat+PG-19 SFT & eval suite."""
    enforce_strict_fp32()
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "phase_d5_v2_pretrained_report.json"

    jobs: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for tier in tiers:
        bs = 1 if tier == "XXL_30M" else 2
        ga = 2 if tier == "XXL_30M" else 1
        use_gc = bool(TIER_EXEC_CFG.get(tier, {}).get("use_grad_ckpt", False))
        for arm, cand in CAMPAIGN_ARMS:
            for seed in seeds:
                jobs.append(
                    run_d5_code_job(
                        tier,
                        arm,
                        cand,
                        seed,
                        dev,
                        n_steps=384,
                        batch_size=bs,
                        grad_accum=ga,
                        seq_cap=512,
                        eval_code_n=32,
                        eval_p3_n=12,
                        eval_pytrace_n=16,
                        max_gen_tokens=160,
                        stageb_dir=stageb_dir,
                        require_pretrained=require_pretrained,
                        pg19_replay_mix=0.50,
                        pg19_replay_seq_len=128,
                        eos_loss_weight=4.0,
                        lambda_anchor=3e-3,
                        sft_lr_mult=0.14,
                        joint_chat_mix=0.25,
                        use_grad_ckpt=use_gc,
                        pg19_eval_seqs=64,
                    )
                )

        summary[tier] = {}
        for arm, _ in CAMPAIGN_ARMS:
            t_jobs = [j for j in jobs if j["tier"] == tier and j["arm"] == arm]
            summary[tier][arm] = {
                "code_ast_valid_rate": mean_std_ddof1([j["code_ast_valid_rate"] for j in t_jobs]),
                "code_empty_or_whitespace_rate": mean_std_ddof1([j["code_empty_or_whitespace_rate"] for j in t_jobs]),
                "code_eos_rate": mean_std_ddof1([j["code_eos_rate"] for j in t_jobs]),
                "code_pass_at_1": mean_std_ddof1([j["code_pass_at_1"] for j in t_jobs]),
                "code_p3_long_pass_at_1": mean_std_ddof1([j["code_p3_long_pass_at_1"] for j in t_jobs]),
                "pytrace_exact_match": mean_std_ddof1([j["pytrace_exact_match"] for j in t_jobs]),
                "pytrace_mean_nll": mean_std_ddof1([j["pytrace_mean_nll"] for j in t_jobs]),
                "pg19_forgetting_pct": mean_std_ddof1([j["pg19_forgetting_pct"] for j in t_jobs]),
            }

        partial = {
            "schema": "imm_v1_38_stage_d_d5_code_report_v1",
            "label": "PRETRAINED_CONFIRMATORY",
            "signed_by_model": SIGNED_BY_MODEL,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "require_pretrained": bool(require_pretrained),
            "tiers": list(tiers),
            "tiers_completed": list(summary.keys()),
            "wall_s": float(time.perf_counter() - t0),
            "summary_ddof1": summary,
            "jobs": jobs,
        }
        atomic_write_json(out_p, partial)

    report = {
        "schema": "imm_v1_38_stage_d_d5_code_report_v1",
        "label": "PRETRAINED_CONFIRMATORY",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "require_pretrained": bool(require_pretrained),
        "tiers": list(tiers),
        "tiers_completed": list(summary.keys()),
        "wall_s": float(time.perf_counter() - t0),
        "summary_ddof1": summary,
        "jobs": jobs,
    }
    atomic_write_json(out_p, report)
    return report


def run_phase_d5(
    out_dir: Path,
    dev: torch.device,
    smoke: bool = False,
    tier: str = "S_250k",
    seeds: tuple[int, ...] = (101, 102, 103),
    stageb_dir: Path | None = None,
    *,
    require_pretrained: bool = False,
) -> dict[str, Any]:
    """Execute Phase D5 Code-SFT + sandboxed evaluation across arms."""
    t0 = time.perf_counter()
    if smoke:
        tier = "XS_125k"
        seeds = (101,)
        arms = [("IMM-PureLM", "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1")]
        n_steps, eval_code_n, eval_p3_n, eval_pt_n = 1, 1, 1, 1
    else:
        arms = list(CAMPAIGN_ARMS)
        n_steps, eval_code_n, eval_p3_n, eval_pt_n = 128, 32, 12, 16

    jobs: list[dict[str, Any]] = []
    for arm, cand in arms:
        for seed in seeds:
            jobs.append(
                run_d5_code_job(
                    tier,
                    arm,
                    cand,
                    seed,
                    dev,
                    n_steps=n_steps,
                    seq_cap=48 if smoke else 512,
                    eval_code_n=eval_code_n,
                    eval_p3_n=eval_p3_n,
                    eval_pytrace_n=eval_pt_n,
                    max_gen_tokens=6 if smoke else 160,
                    train_limit=16 if smoke else None,
                    stageb_dir=stageb_dir,
                    require_pretrained=require_pretrained,
                )
            )

    summary: dict[str, Any] = {}
    for arm, _ in arms:
        pass_vals = [j["code_pass_at_1"] for j in jobs if j["arm"] == arm]
        pt_vals = [j["pytrace_exact_match"] for j in jobs if j["arm"] == arm]
        summary[arm] = {
            "code_pass_at_1": mean_std_ddof1(pass_vals),
            "pytrace_exact_match": mean_std_ddof1(pt_vals),
        }

    report = {
        "schema": "imm_v1_38_stage_d_d5_code_report_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "smoke": bool(smoke),
        "wall_s": float(time.perf_counter() - t0),
        "summary_ddof1": summary,
        "jobs": jobs,
    }
    out_p = out_dir / "phase_d5_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
