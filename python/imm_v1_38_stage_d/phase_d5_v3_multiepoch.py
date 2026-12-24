"""Phase D5_v3: Fair Multi-Epoch Code-SFT (384/1536/3072 steps, max_gen_tokens=320) & Unfiltered Eval."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from imm_v1_11_1_stress.stats_utils import configure_determinism
from imm_v1_19_ext.datasets_1_19 import BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE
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
    evaluate_bad_result_rules,
)
from imm_v1_38_stage_d.phase_d5_code import (
    _load_jsonl,
    align_code_prompt_signature,
    evaluate_python_syntax,
)
from imm_v1_38_stage_d.pretrained_loader import (
    PretrainedCheckpointRequiredError,
    atomic_write_json,
    load_pretrained_stage_c_checkpoint,
    sanitize_receipt_path,
)
from imm_v1_38_stage_d.session_persistence import (
    advance_session_prefix,
    build_stage_d_optimizer,
    generate_from_session,
    init_session_state,
)
from imm_v1_38_stage_d.stage_d_corpora import CHAT_CORPUS_DIR, CODE_CORPUS_DIR
from imm_v1_38_stage_d.tokenizer_codec import StageDTokenizerCodec
from imm_v1_38_stage_e import (
    BOS_ID as BOS_ID_E,
    EOS_ID as EOS_ID_E,
    PAD_ID as PAD_ID_E,
    VOCAB_SIZE_E,
)
from imm_v1_38_stage_e.stage_e_corpus import (
    DEFAULT_STAGE_E_CORPUS_DIR,
    DEFAULT_TOKENIZER_PUBLIC_PATH,
)

DEFAULT_D5_V3_OUT_DIR = Path("/data/imm_v1_38_stage_d_v3_code_out")
DEFAULT_D5_V3_STEP_BUDGETS: tuple[int, ...] = (384, 1536, 3072)
DEFAULT_D5_V3_MAX_GEN_TOKENS = 320
DEFAULT_D5_V3_EVAL_CODE_N = 64
DEFAULT_D5_V3_LR_MULT = 0.14
DEFAULT_D5_V3_REPLAY_MIX = 0.35
DEFAULT_D5_V3_LAMBDA_ANCHOR = 1e-3
DEFAULT_D5_V3_EOS_WEIGHT = 4.0

ARM_CANDIDATE_MAP: dict[str, str] = {arm: cand for arm, cand in CAMPAIGN_ARMS}


class StageE16kCodec:
    """Lossless BPE-16K codec wrapping Stage-E tokenizer_1_38_bpe16k.json (PAD=0, BOS=1, EOS=2)."""

    def __init__(self, tok_path: Path | str = DEFAULT_TOKENIZER_PUBLIC_PATH) -> None:
        self.tok_path = Path(tok_path)
        if not self.tok_path.exists():
            raise FileNotFoundError(f"Stage-E 16K tokenizer missing: {self.tok_path}")
        self.sha256 = hashlib.sha256(self.tok_path.read_bytes()).hexdigest()
        self.tok = Tokenizer.from_file(str(self.tok_path))
        self.vocab_size = int(self.tok.get_vocab_size())
        self.pad_id = int(PAD_ID_E)
        self.bos_id = int(BOS_ID_E)
        self.eos_id = int(EOS_ID_E)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return [int(t) for t in self.tok.encode(text).ids]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.tok.decode([int(t) for t in ids], skip_special_tokens=skip_special_tokens)

    def encode_chat_turns(
        self,
        turns: list[dict[str, str]],
        add_bos: bool = True,
    ) -> dict[str, Any]:
        full_ids: list[int] = [self.bos_id] if add_bos else []
        loss_mask: list[bool] = [False] if add_bos else []
        turn_spans: list[dict[str, Any]] = []
        for idx, turn in enumerate(turns):
            role = str(turn["role"]).strip().lower()
            content = str(turn["content"])
            tag = "<SYS>" if role == "system" else ("<ASST>" if role == "assistant" else "<USER>")
            prefix_str = f"{'\n' if (idx > 0) else ''}{tag}"
            prefix_ids = self.encode(prefix_str)
            body_ids = self.encode(content) + [self.eos_id]
            is_asst = role == "assistant"

            start_idx = len(full_ids)
            full_ids.extend(prefix_ids)
            loss_mask.extend([False] * len(prefix_ids))
            body_start = len(full_ids)
            full_ids.extend(body_ids)
            loss_mask.extend([is_asst] * len(body_ids))
            end_idx = len(full_ids)

            turn_spans.append(
                {
                    "turn_idx": idx,
                    "role": role,
                    "start": start_idx,
                    "body_start": body_start,
                    "end": end_idx,
                }
            )
        return {
            "full_ids": full_ids,
            "assistant_only_loss_mask": loss_mask,
            "turn_spans": turn_spans,
        }

    def encode_chat_prompt(
        self,
        turns: list[dict[str, str]],
        add_bos: bool = True,
    ) -> list[int]:
        full_ids: list[int] = [self.bos_id] if add_bos else []
        for idx, turn in enumerate(turns):
            role = str(turn["role"]).strip().lower()
            content = str(turn["content"])
            tag = "<SYS>" if role == "system" else ("<ASST>" if role == "assistant" else "<USER>")
            prefix_str = f"{'\n' if (idx > 0) else ''}{tag}"
            full_ids.extend(self.encode(prefix_str))
            full_ids.extend(self.encode(content))
            full_ids.append(self.eos_id)
        open_str = "\n<ASST>" if turns else "<ASST>"
        full_ids.extend(self.encode(open_str))
        return full_ids

    def encode_turn_delta(
        self,
        role: str,
        content: str,
        open_assistant: bool = True,
    ) -> list[int]:
        role_norm = str(role).strip().lower()
        tag = "<SYS>" if role_norm == "system" else ("<ASST>" if role_norm == "assistant" else "<USER>")
        out = self.encode(f"\n{tag}") + self.encode(str(content)) + [self.eos_id]
        if open_assistant:
            out.extend(self.encode("\n<ASST>"))
        return out

    def decode_until_eos(self, ids: list[int]) -> str:
        trimmed: list[int] = []
        for raw_tid in ids:
            tid = int(raw_tid)
            if tid == self.eos_id:
                break
            trimmed.append(tid)
        return self.decode(trimmed, skip_special_tokens=True)


def build_code_codec(
    vocab_size: int = VOCAB_SIZE,
    tokenizer_path: Path | str | None = None,
) -> tuple[Any, int, int, int]:
    """Return (codec, pad_id, bos_id, eos_id) matching vocab_size (2048 Stage-D or 16384 Stage-E)."""
    if int(vocab_size) == int(VOCAB_SIZE_E):
        tok_p = Path(tokenizer_path) if tokenizer_path is not None else DEFAULT_TOKENIZER_PUBLIC_PATH
        codec = StageE16kCodec(tok_p)
        return codec, codec.pad_id, codec.bos_id, codec.eos_id
    if int(vocab_size) == int(VOCAB_SIZE):
        codec_d = StageDTokenizerCodec() if tokenizer_path is None else StageDTokenizerCodec(tokenizer_path)
        return codec_d, int(PAD_ID), int(BOS_ID), int(EOS_ID)
    raise ValueError(f"Unsupported vocab_size={vocab_size}; expected {VOCAB_SIZE} or {VOCAB_SIZE_E}")


def _resolve_device(device_str: str) -> torch.device:
    s = str(device_str or "auto").strip().lower()
    if s == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _select_unfiltered_code_test_rows(
    all_te_rows: list[dict[str, Any]],
    eval_code_n: int,
    seed: int = 20261217,
) -> list[dict[str, Any]]:
    """Deterministically stratify test.jsonl across ALL categories with ZERO solution-length filtering."""
    if int(eval_code_n) <= 0 or int(eval_code_n) >= len(all_te_rows):
        return list(all_te_rows)

    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in all_te_rows:
        cat = str(row.get("category", "default"))
        if cat not in by_cat:
            by_cat[cat] = []
        by_cat[cat].append(row)

    preferred = ["mbpp_python", "humaneval_python", "curated_stdlib_algo"]
    cat_order = [c for c in preferred if c in by_cat] + sorted(c for c in by_cat if c not in preferred)

    rng = np.random.default_rng(int(seed))
    for cat in cat_order:
        items = by_cat[cat]
        perm = rng.permutation(len(items))
        by_cat[cat] = [items[int(i)] for i in perm]

    selected: list[dict[str, Any]] = []
    pos_map: dict[str, int] = {c: 0 for c in cat_order}
    while len(selected) < int(eval_code_n):
        progressed = False
        for cat in cat_order:
            pos = pos_map[cat]
            if pos < len(by_cat[cat]):
                selected.append(by_cat[cat][pos])
                pos_map[cat] = pos + 1
                progressed = True
                if len(selected) >= int(eval_code_n):
                    break
        if not progressed:
            break
    return selected


def _weighted_masked_sft_ce_with_eos(
    logits: torch.Tensor,
    inp: torch.Tensor,
    mask: torch.Tensor,
    eos_token_id: int,
    eos_loss_weight: float = 4.0,
) -> torch.Tensor:
    """Compute assistant-only masked CE with explicit EOS token up-weighting (supports EOS=2 or EOS=3)."""
    pred = logits[:, :-1, :].reshape(-1, logits.shape[-1])
    tgt = inp[:, 1:].reshape(-1)
    m_flat = mask[:, 1:].reshape(-1) & (tgt != int(PAD_ID))
    if not bool(m_flat.any()):
        return pred[:1, 0].sum() * 0.0
    ce_tok = F.cross_entropy(pred[m_flat], tgt[m_flat], reduction="none")
    tgt_m = tgt[m_flat]
    tok_w = torch.where(
        tgt_m == int(eos_token_id),
        torch.full_like(ce_tok, float(eos_loss_weight)),
        torch.ones_like(ce_tok),
    )
    return (ce_tok * tok_w).sum() / tok_w.sum()


def _load_replay_memmaps(
    vocab_size: int,
    replay_corpus_dir: Path | None,
) -> dict[str, np.memmap]:
    if int(vocab_size) == int(VOCAB_SIZE_E):
        root = replay_corpus_dir if replay_corpus_dir is not None else DEFAULT_STAGE_E_CORPUS_DIR
        tr_p = root / "train.bin"
        va_p = root / "val.bin"
        if not tr_p.exists() or not va_p.exists():
            raise FileNotFoundError(f"Missing Stage-E replay memmaps in {root}")
        return {
            "train": np.memmap(tr_p, dtype=np.uint16, mode="r"),
            "val": np.memmap(va_p, dtype=np.uint16, mode="r"),
        }
    pg_dir = replay_corpus_dir if replay_corpus_dir is not None else PG19_CORPUS_DIR
    return _load_pg19_memmaps(pg_dir)


def _load_stage_e_checkpoint(
    model: torch.nn.Module,
    ckpt_path: Path,
    dev: torch.device,
) -> dict[str, Any]:
    if not ckpt_path.exists():
        raise PretrainedCheckpointRequiredError(f"Stage-E checkpoint not found: {ckpt_path}")
    sha256_hex = _sha256_file(ckpt_path)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise PretrainedCheckpointRequiredError(f"Unexpected Stage-E checkpoint type in {ckpt_path}")
    sd = raw.get("model_state_dict", raw.get("model", raw))
    if not isinstance(sd, dict):
        raise PretrainedCheckpointRequiredError(f"Unexpected Stage-E state_dict in {ckpt_path}")
    model.load_state_dict(sd, strict=True)
    model.to(dev)
    return {
        "ckpt_path_readonly": sanitize_receipt_path(ckpt_path),
        "sha256": sha256_hex,
        "stage_e_step": int(raw.get("step", -1)),
        "stage_e_tokens_done": int(raw.get("tokens_done", -1)),
        "strict_load": True,
    }


def _aggregate_item_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {
            "count": 0,
            "code_ast_valid_rate": 0.0,
            "code_pass_at_1": 0.0,
            "code_eos_rate": 0.0,
            "truncation_at_max_tokens_rate": 0.0,
            "code_empty_or_whitespace_rate": 0.0,
        }
    denom = float(n)
    ast_hits = sum(1 for r in records if r["ast_valid"])
    pass_hits = sum(1 for r in records if r["passed"])
    eos_hits = sum(1 for r in records if r["emitted_eos"])
    trunc_hits = sum(1 for r in records if r["truncated_at_max_tokens"])
    empty_hits = sum(1 for r in records if r["is_empty"])
    return {
        "count": int(n),
        "code_ast_valid_rate": float(ast_hits / denom),
        "code_pass_at_1": float(pass_hits / denom),
        "code_eos_rate": float(eos_hits / denom),
        "truncation_at_max_tokens_rate": float(trunc_hits / denom),
        "code_empty_or_whitespace_rate": float(empty_hits / denom),
    }


def _evaluate_d5_v3_snapshot(
    model: torch.nn.Module,
    codec: Any,
    bos_id: int,
    eos_id: int,
    dev: torch.device,
    *,
    tier: str,
    te_rows: list[dict[str, Any]],
    p3_rows: list[dict[str, Any]],
    pt_rows: list[dict[str, Any]],
    max_gen_tokens: int,
    replay_mms: dict[str, np.memmap] | None,
    pg_pre: dict[str, float],
    pg19_eval_seqs: int,
    seed: int,
    step_budget: int,
    ckpt_meta: dict[str, Any] | None,
    use_grad_ckpt_train: bool,
) -> dict[str, Any]:
    if hasattr(model, "use_grad_ckpt"):
        model.use_grad_ckpt = False
    model.eval()

    if replay_mms is not None and int(step_budget) > 1:
        ecfg = TIER_EXEC_CFG.get(tier, {"seq_len": 512, "micro_batch": 4})
        eval_bs = int(ecfg["micro_batch"])
        if eval_bs < 1:
            eval_bs = 1
        pg_post = _eval_pg19_split(
            model,
            replay_mms["val"],
            seq_len=int(ecfg["seq_len"]) if dev.type == "cuda" else 64,
            n_seqs=int(pg19_eval_seqs),
            batch_size=eval_bs,
            seed_offset=int(seed) + 3001,
            dev=dev,
        )
        pg19_forgetting_pct = 100.0 * (float(pg_post["ppl"]) - float(pg_pre["ppl"])) / (float(pg_pre["ppl"]) + 1e-8)
    else:
        pg_post = {"ppl": float(pg_pre["ppl"])}
        pg19_forgetting_pct = 0.0

    item_records: list[dict[str, Any]] = []
    with torch.no_grad():
        for ex in te_rows:
            aligned_turns = align_code_prompt_signature(ex)
            p_list = codec.encode_chat_prompt(aligned_turns[:-1], add_bos=True)
            prompt_ids = torch.tensor([p_list], dtype=torch.long, device=dev)
            out_ids = model.generate(
                prompt_ids,
                max_new_tokens=int(max_gen_tokens),
                eos_token_id=int(eos_id),
                temperature=0.0,
            )
            gen_list = out_ids[0, prompt_ids.shape[1] :].tolist()
            emitted_eos = int(eos_id) in gen_list
            truncated = (not emitted_eos) and (len(gen_list) >= int(max_gen_tokens))
            cand_txt = codec.decode_until_eos(gen_list)
            syn = evaluate_python_syntax(cand_txt)
            sb = run_python_in_sandbox(cand_txt, ex["tests"], timeout_s=2.0)

            ref_tok_len = len(codec.encode(str(ex["turns"][-1]["content"]))) + 1
            length_bucket = "short_le_80_tok" if ref_tok_len <= 80 else "long_gt_80_tok"
            item_records.append(
                {
                    "id": str(ex.get("id", "")),
                    "category": str(ex.get("category", "default")),
                    "ref_tok_len": int(ref_tok_len),
                    "length_bucket": length_bucket,
                    "gen_tok_len": int(len(gen_list)),
                    "emitted_eos": bool(emitted_eos),
                    "truncated_at_max_tokens": bool(truncated),
                    "is_empty": bool(syn["is_empty_or_whitespace"]),
                    "ast_valid": bool(syn["substantive_ast_valid"] and sb["ast_valid"]),
                    "passed": bool(sb["passed"]),
                }
            )

    overall = _aggregate_item_records(item_records)
    short_recs = [r for r in item_records if r["length_bucket"] == "short_le_80_tok"]
    long_recs = [r for r in item_records if r["length_bucket"] == "long_gt_80_tok"]
    cats = sorted({r["category"] for r in item_records})
    category_breakdown = {
        cat: _aggregate_item_records([r for r in item_records if r["category"] == cat]) for cat in cats
    }

    # Code-P3-Long
    p3_ast_hits = 0
    p3_empty_hits = 0
    p3_pass_hits = 0
    with torch.no_grad():
        for ex in p3_rows:
            turns = ex["turns"]
            init_ids = codec.encode_chat_turns(turns[:3], add_bos=True)["full_ids"]
            bundle = init_session_state(model, torch.tensor([init_ids], dtype=torch.long, device=dev))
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
                max_new_tokens=int(max_gen_tokens),
                eos_token_id=int(eos_id),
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

    # PyTrace-TokenLM
    pt_exact_hits = 0
    pt_losses: list[float] = []
    with torch.no_grad():
        for ex in pt_rows:
            p_str = f"Trace final acc:\n{ex['code']}\nResult: "
            full_str = p_str + ex["expected_str"]
            p_ids = torch.tensor([[int(bos_id)] + codec.encode(p_str)], dtype=torch.long, device=dev)
            f_ids = torch.tensor([[int(bos_id)] + codec.encode(full_str) + [int(eos_id)]], dtype=torch.long, device=dev)
            lg, _ = model.forward_lm(f_ids)
            p_len = int(p_ids.shape[1])
            ce = F.cross_entropy(lg[0, p_len - 1 : -1, :], f_ids[0, p_len:])
            pt_losses.append(float(ce.item()))
            gen = model.generate(p_ids, max_new_tokens=16, eos_token_id=int(eos_id), temperature=0.0)
            gen_str = codec.decode_until_eos(gen[0, p_len:].tolist()).strip()
            if ex["expected_str"] in gen_str:
                pt_exact_hits += 1

    if hasattr(model, "use_grad_ckpt"):
        model.use_grad_ckpt = bool(use_grad_ckpt_train)
    model.train()

    n_p3 = len(p3_rows) if len(p3_rows) > 0 else 1
    n_pt = len(pt_rows) if len(pt_rows) > 0 else 1
    n_pt_l = len(pt_losses) if len(pt_losses) > 0 else 1
    forgetting_ok = bool(pg19_forgetting_pct <= 15.0)
    return {
        "pg19_pre_ppl": float(pg_pre["ppl"]),
        "pg19_post_ppl": float(pg_post["ppl"]),
        "pg19_forgetting_pct": float(pg19_forgetting_pct),
        "pg19_forgetting_ok": forgetting_ok,
        "pg19_forgetting_le_15_pct": forgetting_ok,
        "eval_code_n": int(overall["count"]),
        "unfiltered_test_eval": True,
        "max_gen_tokens": int(max_gen_tokens),
        "code_eos_rate": float(overall["code_eos_rate"]),
        "code_eos_rate_ok": bool(overall["code_eos_rate"] >= 0.85),
        "truncation_at_max_tokens_rate": float(overall["truncation_at_max_tokens_rate"]),
        "code_ast_valid_rate": float(overall["code_ast_valid_rate"]),
        "code_empty_or_whitespace_rate": float(overall["code_empty_or_whitespace_rate"]),
        "code_pass_at_1": float(overall["code_pass_at_1"]),
        "length_breakdown": {
            "short_le_80_tok": _aggregate_item_records(short_recs),
            "long_gt_80_tok": _aggregate_item_records(long_recs),
        },
        "category_breakdown": category_breakdown,
        "code_p3_long_ast_rate": float(p3_ast_hits / float(n_p3)),
        "code_p3_long_empty_rate": float(p3_empty_hits / float(n_p3)),
        "code_p3_long_pass_at_1": float(p3_pass_hits / float(n_p3)),
        "pytrace_exact_match": float(pt_exact_hits / float(n_pt)),
        "pytrace_mean_nll": float(sum(pt_losses) / float(n_pt_l)),
        "bad_result_evaluation": evaluate_bad_result_rules(
            pg19_forgetting_pct=pg19_forgetting_pct,
            eos_rate=float(overall["code_eos_rate"]),
            code_pass_at_1=float(overall["code_pass_at_1"]),
        ),
        "ckpt_meta": ckpt_meta,
    }


def run_d5_v3_multiepoch_job(
    tier: str,
    arm: str,
    candidate: str,
    seed: int,
    dev: torch.device,
    *,
    corpus_dir: Path = CODE_CORPUS_DIR,
    chat_corpus_dir: Path = CHAT_CORPUS_DIR,
    step_budgets: tuple[int, ...] = DEFAULT_D5_V3_STEP_BUDGETS,
    batch_size: int | None = None,
    grad_accum: int | None = None,
    seq_cap: int = 512,
    eval_code_n: int = DEFAULT_D5_V3_EVAL_CODE_N,
    eval_p3_n: int = 12,
    eval_pytrace_n: int = 16,
    max_gen_tokens: int = DEFAULT_D5_V3_MAX_GEN_TOKENS,
    train_limit: int | None = None,
    stageb_dir: Path | None = None,
    require_pretrained: bool = False,
    stage_e_ckpt: Path | None = None,
    vocab_size: int = VOCAB_SIZE,
    tokenizer_path: Path | None = None,
    replay_corpus_dir: Path | None = None,
    verify_ppl_tol: float = 0.05,
    pg19_replay_mix: float = DEFAULT_D5_V3_REPLAY_MIX,
    pg19_replay_seq_len: int = 128,
    eos_loss_weight: float = DEFAULT_D5_V3_EOS_WEIGHT,
    lambda_anchor: float = DEFAULT_D5_V3_LAMBDA_ANCHOR,
    sft_lr_mult: float = DEFAULT_D5_V3_LR_MULT,
    joint_chat_mix: float = 0.0,
    use_grad_ckpt: bool | None = None,
    pg19_eval_seqs: int = 64,
    skip_pg19_replay: bool = False,
    on_budget_callback: Any | None = None,
) -> list[dict[str, Any]]:
    """Train continuously across step_budgets (384 -> 1536 -> 3072) and evaluate unfiltered test.jsonl at each."""
    enforce_strict_fp32()
    configure_determinism(seed)

    budgets_sorted = tuple(sorted({int(b) for b in step_budgets if int(b) > 0}))
    if not budgets_sorted:
        raise ValueError("step_budgets must contain at least one positive integer")
    total_steps = int(budgets_sorted[-1])
    budget_set = set(budgets_sorted)

    bs = int(batch_size) if batch_size is not None else (1 if tier == "XXL_30M" else 2)
    ga = int(grad_accum) if grad_accum is not None else (2 if tier == "XXL_30M" else 1)
    if ga < 1:
        ga = 1
    use_gc = (
        bool(use_grad_ckpt)
        if use_grad_ckpt is not None
        else (bool(TIER_EXEC_CFG.get(tier, {}).get("use_grad_ckpt", False)) and dev.type == "cuda")
    )

    codec, pad_id, bos_id, eos_id = build_code_codec(vocab_size=int(vocab_size), tokenizer_path=tokenizer_path)
    replay_mms = None if skip_pg19_replay else _load_replay_memmaps(int(vocab_size), replay_corpus_dir)

    tr_rows = _load_jsonl(corpus_dir / "train.jsonl", limit=train_limit)
    all_te_rows = _load_jsonl(corpus_dir / "test.jsonl")
    te_rows = _select_unfiltered_code_test_rows(all_te_rows, eval_code_n)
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

    if not tr_data:
        raise RuntimeError(f"Empty code training dataset in {corpus_dir}")

    chat_tr_data: list[tuple[torch.Tensor, torch.Tensor]] = []
    if float(joint_chat_mix) > 0.0:
        chat_rows = _load_chat_jsonl("train", limit=(64 if train_limit is not None else 800), corpus_dir=chat_corpus_dir)
        chat_tr_data = _prepare_chat_tensors(chat_rows, codec, seq_cap=seq_cap, max_examples=800)

    model = build_v138_model(candidate, tier_name=tier, device=dev, vocab_size=int(vocab_size), enforce_band=True)
    if stage_e_ckpt is not None:
        ckpt_meta: dict[str, Any] | None = _load_stage_e_checkpoint(model, Path(stage_e_ckpt), dev)
    else:
        if int(vocab_size) != int(VOCAB_SIZE) and require_pretrained:
            raise PretrainedCheckpointRequiredError(
                f"Stage-E vocab_size={vocab_size} requires --stage-e-ckpt when require_pretrained=True"
            )
        ckpt_meta = load_pretrained_stage_c_checkpoint(
            model,
            tier,
            arm,
            seed,
            stageb_dir,
            dev,
            require_pretrained=require_pretrained,
            pg_mms=(replay_mms if (require_pretrained and int(vocab_size) == int(VOCAB_SIZE)) else None),
            verify_ppl_tol=verify_ppl_tol,
            eval_n_pg19=pg19_eval_seqs,
        )

    if hasattr(model, "use_grad_ckpt"):
        model.use_grad_ckpt = bool(use_gc)

    with torch.no_grad():
        anchor_params = [(p, p.clone()) for p in model.parameters() if p.requires_grad]

    lr_base = float(V138_TIERS[tier]["lr_base"]) * float(sft_lr_mult)
    opt = build_stage_d_optimizer(model, lr_base=lr_base, weight_decay=0.01, fix_l0_ff2_mup=True)
    init_group_lrs = [float(g["lr"]) for g in opt.param_groups]
    is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0

    if replay_mms is not None and total_steps > 1:
        if ckpt_meta is not None and ckpt_meta.get("pre_sft_val_ppl") is not None:
            pg_pre = {"ppl": float(ckpt_meta["pre_sft_val_ppl"])}
        else:
            ecfg = TIER_EXEC_CFG.get(tier, {"seq_len": 512, "micro_batch": 4})
            eval_bs = int(ecfg["micro_batch"])
            if eval_bs < 1:
                eval_bs = 1
            was_gc = bool(getattr(model, "use_grad_ckpt", False))
            if hasattr(model, "use_grad_ckpt"):
                model.use_grad_ckpt = False
            pg_pre = _eval_pg19_split(
                model,
                replay_mms["val"],
                seq_len=int(ecfg["seq_len"]) if dev.type == "cuda" else 64,
                n_seqs=int(pg19_eval_seqs),
                batch_size=eval_bs,
                seed_offset=int(seed) + 3001,
                dev=dev,
            )
            if hasattr(model, "use_grad_ckpt"):
                model.use_grad_ckpt = was_gc
    else:
        pg_pre = {"ppl": 1.0}

    rng = np.random.default_rng(int(seed) * 3137 + 19)
    model.train()
    losses: list[float] = []
    code_examples_seen = 0
    budget_results: list[dict[str, Any]] = []

    for step_idx in range(total_steps):
        lr_mult = _sft_lr_multiplier(step_idx, total_steps, warmup_frac=0.15, end_lr_ratio=0.15)
        for grp, g_lr in zip(opt.param_groups, init_group_lrs):
            grp["lr"] = float(g_lr) * lr_mult

        opt.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        for _ in range(ga):
            use_chat = bool(chat_tr_data) and (float(rng.random()) < float(joint_chat_mix))
            pool = chat_tr_data if use_chat else tr_data
            idxs = rng.integers(0, len(pool), size=bs)
            if not use_chat:
                code_examples_seen += bs
            batch = [pool[int(i)] for i in idxs]
            mlen = 0
            for seq_t, _ in batch:
                if int(seq_t.shape[0]) > mlen:
                    mlen = int(seq_t.shape[0])
            inp = torch.full((bs, mlen), int(pad_id), dtype=torch.long, device=dev)
            mask = torch.zeros((bs, mlen), dtype=torch.bool, device=dev)
            for bi, (seq_t, m_t) in enumerate(batch):
                n = int(seq_t.shape[0])
                inp[bi, :n] = seq_t.to(dev)
                mask[bi, :n] = m_t.to(dev)

            lg, _ = model.forward_lm(inp)
            ce_sft = _weighted_masked_sft_ce_with_eos(
                lg, inp, mask, eos_token_id=int(eos_id), eos_loss_weight=float(eos_loss_weight)
            )
            aux_sft = (
                compute_aux_mse_v136(model, 0.15, 0.0) + 3.0 * compute_beta_sparsity_loss_v136(model)
                if is_imm
                else ce_sft.new_zeros(())
            )

            if replay_mms is not None and float(pg19_replay_mix) > 0.0:
                pg_xb = _sample_pg19_batch(replay_mms["train"], bs, int(pg19_replay_seq_len), rng, dev)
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

        step_num = step_idx + 1
        if step_num in budget_set:
            snap = _evaluate_d5_v3_snapshot(
                model,
                codec,
                bos_id,
                eos_id,
                dev,
                tier=tier,
                te_rows=te_rows,
                p3_rows=p3_rows,
                pt_rows=pt_rows,
                max_gen_tokens=int(max_gen_tokens),
                replay_mms=replay_mms,
                pg_pre=pg_pre,
                pg19_eval_seqs=int(pg19_eval_seqs),
                seed=int(seed),
                step_budget=int(step_num),
                ckpt_meta=ckpt_meta,
                use_grad_ckpt_train=bool(use_gc and step_num < total_steps),
            )
            eff_epochs = float(code_examples_seen) / float(len(tr_data))
            job_rec = {
                "schema": "imm_v1_38_stage_d_d5_v3_job_v1",
                "signed_by_model": SIGNED_BY_MODEL,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "tier": tier,
                "arm": arm,
                "candidate": candidate,
                "seed": int(seed),
                "vocab_size": int(vocab_size),
                "sft_steps": int(step_num),
                "step_budgets": list(budgets_sorted),
                "code_train_size": int(len(tr_data)),
                "code_examples_seen": int(code_examples_seen),
                "effective_code_epochs": float(eff_epochs),
                "sft_lr_mult": float(sft_lr_mult),
                "sft_peak_lr": float(lr_base),
                "pg19_replay_mix": float(pg19_replay_mix),
                "joint_chat_mix": float(joint_chat_mix),
                "lambda_anchor": float(lambda_anchor),
                "eos_loss_weight": float(eos_loss_weight),
                "batch_size": int(bs),
                "grad_accum": int(ga),
                "final_loss": float(losses[-1]) if losses else 0.0,
                **snap,
            }
            budget_results.append(job_rec)
            if on_budget_callback is not None:
                on_budget_callback(job_rec)

    del anchor_params, model, opt
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return budget_results


def _compute_d5_v3_summary_ddof1(jobs: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    tiers = sorted({str(j["tier"]) for j in jobs})
    for tier in tiers:
        summary[tier] = {}
        arms_present = [a for a, _ in CAMPAIGN_ARMS if any(j["tier"] == tier and j["arm"] == a for j in jobs)]
        for arm in arms_present:
            arm_jobs = [j for j in jobs if j["tier"] == tier and j["arm"] == arm]
            budgets = sorted({int(j["sft_steps"]) for j in arm_jobs})
            summary[tier][arm] = {}
            for b in budgets:
                b_jobs = [j for j in arm_jobs if int(j["sft_steps"]) == b]
                summary[tier][arm][str(b)] = {
                    "n_seeds": int(len(b_jobs)),
                    "effective_code_epochs": mean_std_ddof1([float(j["effective_code_epochs"]) for j in b_jobs]),
                    "code_ast_valid_rate": mean_std_ddof1([float(j["code_ast_valid_rate"]) for j in b_jobs]),
                    "code_pass_at_1": mean_std_ddof1([float(j["code_pass_at_1"]) for j in b_jobs]),
                    "code_eos_rate": mean_std_ddof1([float(j["code_eos_rate"]) for j in b_jobs]),
                    "truncation_at_max_tokens_rate": mean_std_ddof1(
                        [float(j["truncation_at_max_tokens_rate"]) for j in b_jobs]
                    ),
                    "code_empty_or_whitespace_rate": mean_std_ddof1(
                        [float(j["code_empty_or_whitespace_rate"]) for j in b_jobs]
                    ),
                    "code_p3_long_pass_at_1": mean_std_ddof1([float(j["code_p3_long_pass_at_1"]) for j in b_jobs]),
                    "pytrace_exact_match": mean_std_ddof1([float(j["pytrace_exact_match"]) for j in b_jobs]),
                    "pg19_forgetting_pct": mean_std_ddof1([float(j["pg19_forgetting_pct"]) for j in b_jobs]),
                    "short_le_80_pass_at_1": mean_std_ddof1(
                        [float(j["length_breakdown"]["short_le_80_tok"]["code_pass_at_1"]) for j in b_jobs]
                    ),
                    "long_gt_80_pass_at_1": mean_std_ddof1(
                        [float(j["length_breakdown"]["long_gt_80_tok"]["code_pass_at_1"]) for j in b_jobs]
                    ),
                }
    return summary


def _merge_into_shared_summary(summary_path: Path, new_jobs: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
    """Thread/process-safe atomic merge into d5_v3_summary.json with dashboard readout status flags."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = summary_path.with_suffix(".lock")
    with lock_path.open("w", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            existing_jobs: list[dict[str, Any]] = []
            if summary_path.exists():
                try:
                    prev = json.loads(summary_path.read_text(encoding="utf-8"))
                    existing_jobs = list(prev.get("jobs", []))
                except Exception:
                    existing_jobs = []

            merged_map: dict[tuple[str, str, int, int], dict[str, Any]] = {}
            for j in existing_jobs:
                key = (str(j["tier"]), str(j["arm"]), int(j["seed"]), int(j["sft_steps"]))
                merged_map[key] = j
            for j in new_jobs:
                key = (str(j["tier"]), str(j["arm"]), int(j["seed"]), int(j["sft_steps"]))
                merged_map[key] = j

            merged_jobs = sorted(
                merged_map.values(),
                key=lambda x: (str(x["tier"]), str(x["arm"]), int(x["seed"]), int(x["sft_steps"])),
            )
            arms_completed = [a for a, _ in CAMPAIGN_ARMS if any(j["arm"] == a for j in merged_jobs)]
            all_three = all(a in arms_completed for a, _ in CAMPAIGN_ARMS)
            has_imm = "IMM-PureLM" in arms_completed
            if all_three:
                readout_status = "FULL_3ARM_COMPLETE"
                banner = "[FULL 3-ARM]"
            elif has_imm:
                readout_status = "IMM_FIRST_INITIAL_READOUT"
                banner = "[IMM-FIRST INITIAL READOUT]"
            else:
                readout_status = "IN_PROGRESS"
                banner = "[IN PROGRESS]"

            payload = {
                "schema": "imm_v1_38_stage_d_d5_v3_summary_v1",
                "signed_by_model": SIGNED_BY_MODEL,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "readout_status": readout_status,
                "dashboard_banner": banner,
                "arms_completed": arms_completed,
                "wall_s": float(wall_s),
                "summary_ddof1": _compute_d5_v3_summary_ddof1(merged_jobs),
                "jobs": merged_jobs,
            }
            atomic_write_json(summary_path, payload)
            return payload
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def run_phase_d5_v3_suite(
    out_dir: Path,
    dev: torch.device,
    *,
    arms: tuple[str, ...] = tuple(a for a, _ in CAMPAIGN_ARMS),
    seeds: tuple[int, ...] = (101, 102, 103),
    tier: str = "XXL_30M",
    step_budgets: tuple[int, ...] = DEFAULT_D5_V3_STEP_BUDGETS,
    max_gen_tokens: int = DEFAULT_D5_V3_MAX_GEN_TOKENS,
    output_name: str = "phase_d5_v3_report.json",
    stageb_dir: Path | None = None,
    require_pretrained: bool = False,
    stage_e_ckpt: Path | None = None,
    vocab_size: int = VOCAB_SIZE,
    tokenizer_path: Path | None = None,
    replay_corpus_dir: Path | None = None,
    corpus_dir: Path = CODE_CORPUS_DIR,
    eval_code_n: int = DEFAULT_D5_V3_EVAL_CODE_N,
    eval_p3_n: int = 12,
    eval_pytrace_n: int = 16,
    batch_size: int | None = None,
    grad_accum: int | None = None,
    seq_cap: int = 512,
    sft_lr_mult: float = DEFAULT_D5_V3_LR_MULT,
    pg19_replay_mix: float = DEFAULT_D5_V3_REPLAY_MIX,
    lambda_anchor: float = DEFAULT_D5_V3_LAMBDA_ANCHOR,
    eos_loss_weight: float = DEFAULT_D5_V3_EOS_WEIGHT,
    joint_chat_mix: float = 0.0,
    pg19_eval_seqs: int = 64,
    skip_pg19_replay: bool = False,
    train_limit: int | None = None,
) -> dict[str, Any]:
    """Run D5_v3 multi-epoch Code-SFT across requested arms/seeds/step_budgets with atomic JSON streaming."""
    enforce_strict_fp32()
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / output_name
    shared_summary_p = out_dir / "d5_v3_summary.json"

    for arm in arms:
        if arm not in ARM_CANDIDATE_MAP:
            raise ValueError(f"Unknown arm={arm!r}; expected one of {list(ARM_CANDIDATE_MAP.keys())}")

    jobs: list[dict[str, Any]] = []

    def _build_report() -> dict[str, Any]:
        return {
            "schema": "imm_v1_38_stage_d_d5_v3_report_v1",
            "signed_by_model": SIGNED_BY_MODEL,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tier": tier,
            "vocab_size": int(vocab_size),
            "arms": list(arms),
            "seeds": [int(s) for s in seeds],
            "step_budgets": [int(b) for b in step_budgets],
            "max_gen_tokens": int(max_gen_tokens),
            "eval_code_n": int(eval_code_n),
            "unfiltered_test_eval": True,
            "require_pretrained": bool(require_pretrained),
            "wall_s": float(time.perf_counter() - t0),
            "summary_ddof1": _compute_d5_v3_summary_ddof1(jobs),
            "jobs": jobs,
        }

    def _on_budget(job_rec: dict[str, Any]) -> None:
        jobs.append(job_rec)
        atomic_write_json(out_p, _build_report())
        _merge_into_shared_summary(shared_summary_p, [job_rec], float(time.perf_counter() - t0))

    for arm in arms:
        cand = ARM_CANDIDATE_MAP[arm]
        for seed in seeds:
            run_d5_v3_multiepoch_job(
                tier,
                arm,
                cand,
                int(seed),
                dev,
                corpus_dir=corpus_dir,
                step_budgets=step_budgets,
                batch_size=batch_size,
                grad_accum=grad_accum,
                seq_cap=seq_cap,
                eval_code_n=eval_code_n,
                eval_p3_n=eval_p3_n,
                eval_pytrace_n=eval_pytrace_n,
                max_gen_tokens=max_gen_tokens,
                train_limit=train_limit,
                stageb_dir=stageb_dir,
                require_pretrained=require_pretrained,
                stage_e_ckpt=stage_e_ckpt,
                vocab_size=vocab_size,
                tokenizer_path=tokenizer_path,
                replay_corpus_dir=replay_corpus_dir,
                pg19_replay_mix=pg19_replay_mix,
                eos_loss_weight=eos_loss_weight,
                lambda_anchor=lambda_anchor,
                sft_lr_mult=sft_lr_mult,
                joint_chat_mix=joint_chat_mix,
                pg19_eval_seqs=pg19_eval_seqs,
                skip_pg19_replay=skip_pg19_replay,
                on_budget_callback=_on_budget,
            )

    final_report = _build_report()
    atomic_write_json(out_p, final_report)
    _merge_into_shared_summary(shared_summary_p, jobs, float(time.perf_counter() - t0))
    return final_report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="IMM v1.38 Phase D5_v3 Multi-Epoch Code-SFT Runner")
    parser.add_argument(
        "--arms",
        nargs="+",
        default=[a for a, _ in CAMPAIGN_ARMS],
        choices=[a for a, _ in CAMPAIGN_ARMS],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103])
    parser.add_argument("--tier", type=str, default="XXL_30M")
    parser.add_argument("--step-budgets", nargs="+", type=int, default=list(DEFAULT_D5_V3_STEP_BUDGETS))
    parser.add_argument("--max-gen-tokens", type=int, default=DEFAULT_D5_V3_MAX_GEN_TOKENS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_D5_V3_OUT_DIR)
    parser.add_argument("--output-name", type=str, default="phase_d5_v3_report.json")
    parser.add_argument("--stageb-dir", type=Path, default=None)
    parser.add_argument("--require-pretrained", action="store_true")
    parser.add_argument("--stage-e-ckpt", type=Path, default=None)
    parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    parser.add_argument("--tokenizer-path", type=Path, default=None)
    parser.add_argument("--replay-corpus-dir", type=Path, default=None)
    parser.add_argument("--corpus-dir", type=Path, default=CODE_CORPUS_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--eval-code-n", type=int, default=DEFAULT_D5_V3_EVAL_CODE_N)
    parser.add_argument("--eval-p3-n", type=int, default=12)
    parser.add_argument("--eval-pytrace-n", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--seq-cap", type=int, default=512)
    parser.add_argument("--lr-mult", type=float, default=DEFAULT_D5_V3_LR_MULT)
    parser.add_argument("--pg19-replay-mix", type=float, default=DEFAULT_D5_V3_REPLAY_MIX)
    parser.add_argument("--lambda-anchor", type=float, default=DEFAULT_D5_V3_LAMBDA_ANCHOR)
    parser.add_argument("--eos-loss-weight", type=float, default=DEFAULT_D5_V3_EOS_WEIGHT)
    parser.add_argument("--joint-chat-mix", type=float, default=0.0)
    parser.add_argument("--pg19-eval-seqs", type=int, default=64)
    parser.add_argument("--skip-pg19-replay", action="store_true")
    parser.add_argument("--train-limit", type=int, default=None)
    args = parser.parse_args(argv)

    dev = _resolve_device(args.device)
    rep = run_phase_d5_v3_suite(
        out_dir=args.out_dir,
        dev=dev,
        arms=tuple(args.arms),
        seeds=tuple(args.seeds),
        tier=args.tier,
        step_budgets=tuple(args.step_budgets),
        max_gen_tokens=int(args.max_gen_tokens),
        output_name=args.output_name,
        stageb_dir=args.stageb_dir,
        require_pretrained=bool(args.require_pretrained),
        stage_e_ckpt=args.stage_e_ckpt,
        vocab_size=int(args.vocab_size),
        tokenizer_path=args.tokenizer_path,
        replay_corpus_dir=args.replay_corpus_dir,
        corpus_dir=args.corpus_dir,
        eval_code_n=int(args.eval_code_n),
        eval_p3_n=int(args.eval_p3_n),
        eval_pytrace_n=int(args.eval_pytrace_n),
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seq_cap=int(args.seq_cap),
        sft_lr_mult=float(args.lr_mult),
        pg19_replay_mix=float(args.pg19_replay_mix),
        lambda_anchor=float(args.lambda_anchor),
        eos_loss_weight=float(args.eos_loss_weight),
        joint_chat_mix=float(args.joint_chat_mix),
        pg19_eval_seqs=int(args.pg19_eval_seqs),
        skip_pg19_replay=bool(args.skip_pg19_replay),
        train_limit=args.train_limit,
    )
    print(
        json.dumps(
            {
                "signed_by_model": rep["signed_by_model"],
                "tier": rep["tier"],
                "arms": rep["arms"],
                "step_budgets": rep["step_budgets"],
                "n_jobs": len(rep["jobs"]),
                "wall_s": rep["wall_s"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
