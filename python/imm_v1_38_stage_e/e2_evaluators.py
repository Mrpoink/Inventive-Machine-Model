"""Offline Zero-Shot E2 Benchmark Evaluators & Held-Out Domain PPL for Stage E.

Enforces strict torch.no_grad(), monkey-patches Tensor.backward() during eval,
verifies parameter SHA-256 immutability before and after evaluation, and preserves
strict IEEE FP32 (allow_tf32=False) with zero banned AST scaffold operations.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from imm_v1_38_precursor.models_1_38 import enforce_strict_fp32
from imm_v1_38_stage_e import BOS_ID, PAD_ID, SIGNED_BY_MODEL
from imm_v1_38_stage_e.stage_e_corpus import (
    DEFAULT_E2_DIR,
    DEFAULT_STAGE_E_CORPUS_DIR,
    DEFAULT_TOKENIZER_PUBLIC_PATH,
)


def compute_model_param_sha256(model: nn.Module) -> str:
    """Compute deterministic SHA-256 across all model parameters."""
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode("utf-8"))
        arr = p.data.cpu().contiguous().numpy()
        h.update(arr.tobytes())
    return h.hexdigest()


def compute_model_grad_sha256(model: nn.Module) -> str:
    """Compute deterministic SHA-256 across all parameter .grad tensors (or None)."""
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode("utf-8"))
        if p.grad is None:
            h.update(b"<NONE>")
        else:
            arr = p.grad.data.cpu().contiguous().numpy()
            h.update(arr.tobytes())
    return h.hexdigest()


def _iter_optimizer_classes_with_step() -> list[type[torch.optim.Optimizer]]:
    classes: list[type[torch.optim.Optimizer]] = []
    stack: list[type[Any]] = [torch.optim.Optimizer]
    seen: set[type[Any]] = set()
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.add(cls)
        if "step" in cls.__dict__:
            classes.append(cls)
        stack.extend(cls.__subclasses__())
    return classes


def assert_zero_grad_eval(
    model: nn.Module,
    eval_fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> tuple[Any, dict[str, Any]]:
    """Run eval_fn strictly under torch.no_grad(), blocking grad/optim ops and verifying param/grad immutability."""
    enforce_strict_fp32()
    if not all(p.grad is None for p in model.parameters()):
        raise RuntimeError("ZERO_GRAD_VIOLATION: non-None grad before zero-grad eval!")
    was_training = bool(model.training)
    model.eval()
    sha_before = compute_model_param_sha256(model)
    grad_sha_before = compute_model_grad_sha256(model)

    orig_tensor_backward = torch.Tensor.backward
    orig_autograd_backward = torch.autograd.backward
    orig_autograd_grad = torch.autograd.grad
    orig_opt_steps = [(cls, cls.__dict__["step"]) for cls in _iter_optimizer_classes_with_step()]

    def _forbidden_grad_or_opt_op(*_a: Any, **_kw: Any) -> None:
        raise RuntimeError("ZERO_GRAD_VIOLATION: gradient/optimizer op forbidden during zero-grad eval!")

    torch.Tensor.backward = _forbidden_grad_or_opt_op  # type: ignore[method-assign]
    torch.autograd.backward = _forbidden_grad_or_opt_op  # type: ignore[assignment]
    torch.autograd.grad = _forbidden_grad_or_opt_op  # type: ignore[assignment]
    for cls, _ in orig_opt_steps:
        cls.step = _forbidden_grad_or_opt_op  # type: ignore[method-assign]
    try:
        with torch.no_grad():
            if torch.is_grad_enabled():
                raise RuntimeError("ZERO_GRAD_VIOLATION: torch.is_grad_enabled() is True during zero-grad eval!")
            result = eval_fn(model, *args, **kwargs)
    finally:
        torch.Tensor.backward = orig_tensor_backward  # type: ignore[method-assign]
        torch.autograd.backward = orig_autograd_backward  # type: ignore[assignment]
        torch.autograd.grad = orig_autograd_grad  # type: ignore[assignment]
        for cls, orig_step in orig_opt_steps:
            cls.step = orig_step  # type: ignore[method-assign]
        if was_training:
            model.train()

    if not all(p.grad is None for p in model.parameters()):
        raise RuntimeError("ZERO_GRAD_VIOLATION: non-None grad populated during zero-grad eval!")
    sha_after = compute_model_param_sha256(model)
    grad_sha_after = compute_model_grad_sha256(model)
    if sha_before != sha_after:
        raise RuntimeError(f"ZERO_GRAD_VIOLATION: param SHA mutated ({sha_before} != {sha_after})")
    if grad_sha_before != grad_sha_after:
        raise RuntimeError(f"ZERO_GRAD_VIOLATION: grad SHA mutated ({grad_sha_before} != {grad_sha_after})")

    return result, {"zero_grad_verified": True, "param_sha256": sha_after, "grad_sha256": grad_sha_after}


def _score_sequences_batched(
    model: nn.Module,
    seqs: list[list[int]],
    prefix_lens: list[int],
    device: torch.device,
    batch_size: int = 32,
) -> list[tuple[float, int]]:
    """Compute exact sum of next-token log-probs over suffix positions [prefix_len .. len-1]."""
    results: list[tuple[float, int]] = []
    n = len(seqs)
    for start in range(0, n, batch_size):
        chunk_seqs = seqs[start : start + batch_size]
        chunk_pfx = prefix_lens[start : start + batch_size]
        max_len = 0
        for s in chunk_seqs:
            if len(s) > max_len:
                max_len = len(s)
        bsz = len(chunk_seqs)
        xb = torch.full((bsz, max_len), PAD_ID, dtype=torch.long, device=device)
        mask = torch.zeros((bsz, max_len - 1), dtype=torch.float32, device=device)
        tok_counts: list[int] = []
        for bi, (s, p_len) in enumerate(zip(chunk_seqs, chunk_pfx)):
            slen = len(s)
            xb[bi, :slen] = torch.tensor(s, dtype=torch.long, device=device)
            # Logit at position t predicts token t+1; suffix tokens start at index p_len
            lo = 0 if p_len <= 1 else (p_len - 1)
            hi = slen - 1
            if hi > lo:
                mask[bi, lo:hi] = 1.0
                tok_counts.append(hi - lo)
            else:
                tok_counts.append(0)

        logits, _ = model.forward_lm(xb)
        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
        tgt = xb[:, 1:].unsqueeze(-1)
        tok_lp = log_probs.gather(-1, tgt).squeeze(-1)
        seq_lp = (tok_lp * mask).sum(dim=-1)
        for bi in range(bsz):
            results.append((float(seq_lp[bi].item()), int(tok_counts[bi])))
    return results


def evaluate_blimp(
    model: nn.Module,
    tok: Tokenizer,
    device: torch.device,
    e2_dir: Path = DEFAULT_E2_DIR,
    batch_size: int = 32,
    max_per_paradigm: int | None = None,
) -> dict[str, Any]:
    """Evaluate zero-shot pairwise grammatical minimal-pair accuracy across all 67 BLiMP paradigms."""
    blimp_p = e2_dir / "blimp.jsonl"
    by_paradigm: dict[str, list[tuple[str, str]]] = {}
    with blimp_p.open("r", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            p_name = str(r["paradigm"])
            lst = by_paradigm.setdefault(p_name, [])
            if max_per_paradigm is None or len(lst) < int(max_per_paradigm):
                lst.append((str(r["sentence_good"]), str(r["sentence_bad"])))

    all_good_seqs: list[list[int]] = []
    all_bad_seqs: list[list[int]] = []
    all_paradigms: list[str] = []
    for p_name in sorted(by_paradigm.keys()):
        pairs = by_paradigm[p_name]
        enc_g = tok.encode_batch([g for g, _ in pairs])
        enc_b = tok.encode_batch([b for _, b in pairs])
        for eg, eb in zip(enc_g, enc_b):
            all_good_seqs.append([BOS_ID] + eg.ids)
            all_bad_seqs.append([BOS_ID] + eb.ids)
            all_paradigms.append(p_name)

    pfx_g = [1] * len(all_good_seqs)
    pfx_b = [1] * len(all_bad_seqs)
    scores_g = _score_sequences_batched(model, all_good_seqs, pfx_g, device=device, batch_size=batch_size)
    scores_b = _score_sequences_batched(model, all_bad_seqs, pfx_b, device=device, batch_size=batch_size)

    p_correct: dict[str, int] = {p: 0 for p in by_paradigm}
    p_total: dict[str, int] = {p: 0 for p in by_paradigm}
    tot_correct = 0
    for p_name, (lg, _), (lb, _) in zip(all_paradigms, scores_g, scores_b):
        p_total[p_name] += 1
        if lg > lb:
            p_correct[p_name] += 1
            tot_correct += 1

    per_paradigm_acc = {
        p: float(p_correct[p] / p_total[p]) if p_total[p] > 0 else 0.0 for p in sorted(by_paradigm.keys())
    }
    macro_acc = float(sum(per_paradigm_acc.values()) / len(per_paradigm_acc)) if per_paradigm_acc else 0.0
    micro_acc = float(tot_correct / len(all_paradigms)) if all_paradigms else 0.0
    return {
        "paradigm_count": int(len(per_paradigm_acc)),
        "pair_count": int(len(all_paradigms)),
        "macro_accuracy": macro_acc,
        "micro_accuracy": micro_acc,
        "per_paradigm_accuracy": per_paradigm_acc,
    }


def evaluate_lambada(
    model: nn.Module,
    tok: Tokenizer,
    device: torch.device,
    e2_dir: Path = DEFAULT_E2_DIR,
    batch_size: int = 32,
    max_examples: int | None = None,
) -> dict[str, Any]:
    """Evaluate zero-shot LAMBADA final-word exact match accuracy and final-word perplexity."""
    lambada_p = e2_dir / "lambada.jsonl"
    items: list[tuple[list[int], list[int], str]] = []
    with lambada_p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if max_examples is not None and len(items) >= int(max_examples):
                break
            txt = str(json.loads(line)["text"]).rstrip()
            sp_idx = txt.rfind(" ")
            if sp_idx <= 0:
                continue
            prefix_str = txt[:sp_idx]
            target_str = txt[sp_idx:]
            pfx_ids = [BOS_ID] + tok.encode(prefix_str).ids
            tgt_ids = tok.encode(target_str).ids
            if not tgt_ids:
                continue
            items.append((pfx_ids, tgt_ids, target_str.strip()))

    full_seqs = [p + t for p, t, _ in items]
    pfx_lens = [len(p) for p, _, _ in items]
    scores = _score_sequences_batched(model, full_seqs, pfx_lens, device=device, batch_size=batch_size)

    total_word_nll = 0.0
    total_tok_nll = 0.0
    total_toks = 0
    exact_word_hits = 0

    # Check exact greedy match on each sequence (batched by target length or single-item)
    for idx, (pfx_ids, tgt_ids, target_word) in enumerate(items):
        word_lp, n_toks = scores[idx]
        total_word_nll += -word_lp
        total_tok_nll += -word_lp
        total_toks += n_toks

        # Greedy rollout of len(tgt_ids) tokens without .argmax()
        cur_t = torch.tensor([pfx_ids], dtype=torch.long, device=device)
        gen_out = model.generate(cur_t, max_new_tokens=len(tgt_ids), eos_token_id=None, temperature=0.0)
        pred_ids = [int(x) for x in gen_out[0, len(pfx_ids) :].tolist()]
        pred_word = tok.decode(pred_ids, skip_special_tokens=True).strip()
        if pred_ids == tgt_ids or pred_word == target_word:
            exact_word_hits += 1

    n_items = len(items)
    mean_word_nll = float(total_word_nll / n_items) if n_items > 0 else 0.0
    mean_tok_nll = float(total_tok_nll / total_toks) if total_toks > 0 else 0.0
    word_ppl = float(math.exp(mean_word_nll)) if mean_word_nll < 50.0 else float(math.exp(50.0))
    tok_ppl = float(math.exp(mean_tok_nll)) if mean_tok_nll < 50.0 else float(math.exp(50.0))
    return {
        "example_count": int(n_items),
        "exact_match_accuracy": float(exact_word_hits / n_items) if n_items > 0 else 0.0,
        "final_word_ppl": word_ppl,
        "final_token_ppl": tok_ppl,
    }


def _evaluate_mc_dataset(
    model: nn.Module,
    tok: Tokenizer,
    device: torch.device,
    prompts: list[str],
    choices_list: list[list[str]],
    gold_indices: list[int],
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate zero-shot multiple-choice accuracy (raw and length-normalized log-likelihood)."""
    flat_seqs: list[list[int]] = []
    flat_pfx_lens: list[int] = []
    flat_char_lens: list[int] = []
    item_slices: list[tuple[int, int, int]] = []

    for prompt, choices, gold in zip(prompts, choices_list, gold_indices):
        p_ids = [BOS_ID] + tok.encode(prompt).ids
        start_i = len(flat_seqs)
        for ch in choices:
            c_ids = tok.encode(ch).ids
            flat_seqs.append(p_ids + c_ids)
            flat_pfx_lens.append(len(p_ids))
            ch_len = len(ch.strip())
            flat_char_lens.append(ch_len if ch_len > 0 else 1)
        item_slices.append((start_i, len(choices), int(gold)))

    flat_scores = _score_sequences_batched(model, flat_seqs, flat_pfx_lens, device=device, batch_size=batch_size)

    raw_hits = 0
    norm_hits = 0
    tok_norm_hits = 0
    for start_i, n_ch, gold in item_slices:
        best_raw_j = 0
        best_norm_j = 0
        best_tok_j = 0
        lp0, tc0 = flat_scores[start_i]
        cl0 = flat_char_lens[start_i]
        best_raw_v = lp0
        best_norm_v = lp0 / float(cl0)
        best_tok_v = lp0 / float(tc0 if tc0 > 0 else 1)
        for j in range(1, n_ch):
            lp, tc = flat_scores[start_i + j]
            cl = flat_char_lens[start_i + j]
            v_norm = lp / float(cl)
            v_tok = lp / float(tc if tc > 0 else 1)
            if lp > best_raw_v:
                best_raw_v = lp
                best_raw_j = j
            if v_norm > best_norm_v:
                best_norm_v = v_norm
                best_norm_j = j
            if v_tok > best_tok_v:
                best_tok_v = v_tok
                best_tok_j = j
        if best_raw_j == gold:
            raw_hits += 1
        if best_norm_j == gold:
            norm_hits += 1
        if best_tok_j == gold:
            tok_norm_hits += 1

    n_items = len(item_slices)
    return {
        "example_count": int(n_items),
        "acc_norm": float(norm_hits / n_items) if n_items > 0 else 0.0,
        "acc_tok_norm": float(tok_norm_hits / n_items) if n_items > 0 else 0.0,
        "acc_raw": float(raw_hits / n_items) if n_items > 0 else 0.0,
    }


def evaluate_piqa(
    model: nn.Module,
    tok: Tokenizer,
    device: torch.device,
    e2_dir: Path = DEFAULT_E2_DIR,
    batch_size: int = 32,
    max_examples: int | None = None,
) -> dict[str, Any]:
    """Evaluate zero-shot PIQA validation split."""
    piqa_p = e2_dir / "piqa.jsonl"
    prompts: list[str] = []
    choices_list: list[list[str]] = []
    gold_indices: list[int] = []
    with piqa_p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if max_examples is not None and len(prompts) >= int(max_examples):
                break
            r = json.loads(line)
            prompts.append(f"Question: {r['goal']}\nAnswer:")
            choices_list.append([f" {r['sol1']}", f" {r['sol2']}"])
            gold_indices.append(int(r["label"]))
    return _evaluate_mc_dataset(model, tok, device, prompts, choices_list, gold_indices, batch_size=batch_size)


def evaluate_arc_easy(
    model: nn.Module,
    tok: Tokenizer,
    device: torch.device,
    e2_dir: Path = DEFAULT_E2_DIR,
    batch_size: int = 32,
    max_examples: int | None = None,
) -> dict[str, Any]:
    """Evaluate zero-shot ARC-Easy test split."""
    arc_p = e2_dir / "arc_easy.jsonl"
    prompts: list[str] = []
    choices_list: list[list[str]] = []
    gold_indices: list[int] = []
    with arc_p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if max_examples is not None and len(prompts) >= int(max_examples):
                break
            r = json.loads(line)
            labels = [str(x) for x in r["choice_labels"]]
            texts = [str(x) for x in r["choice_texts"]]
            ans_key = str(r["answer_key"])
            if ans_key not in labels:
                continue
            prompts.append(f"Question: {r['question']}\nAnswer:")
            choices_list.append([f" {ct}" for ct in texts])
            gold_indices.append(labels.index(ans_key))
    return _evaluate_mc_dataset(model, tok, device, prompts, choices_list, gold_indices, batch_size=batch_size)


def evaluate_bin_ppl(
    model: nn.Module,
    bin_path: Path,
    device: torch.device,
    seq_len: int = 512,
    batch_size: int = 8,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Evaluate contiguous non-overlapping perplexity on a uint16 .bin shard."""
    mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n_chunks = int(mm.size) // int(seq_len)
    if n_chunks == 0:
        return {"tokens_eval": 0, "nll": 0.0, "ppl": 1.0}

    total_nll = 0.0
    total_toks = 0
    batches_done = 0
    for start_c in range(0, n_chunks, batch_size):
        if max_batches is not None and batches_done >= int(max_batches):
            break
        end_c = start_c + batch_size
        if end_c > n_chunks:
            end_c = n_chunks
        arr = np.stack(
            [np.asarray(mm[c * seq_len : (c + 1) * seq_len], dtype=np.int64) for c in range(start_c, end_c)],
            axis=0,
        )
        xb = torch.from_numpy(arr).to(device)
        logits, _ = model.forward_lm(xb)
        pred = logits[:, :-1, :].reshape(-1, logits.shape[-1])
        tgt = xb[:, 1:].reshape(-1)
        valid = tgt != PAD_ID
        n_val = int(valid.sum().item())
        if n_val > 0:
            loss_sum = F.cross_entropy(pred[valid], tgt[valid], reduction="sum")
            total_nll += float(loss_sum.item())
            total_toks += n_val
        batches_done += 1

    mean_nll = float(total_nll / total_toks) if total_toks > 0 else 0.0
    ppl = float(math.exp(mean_nll)) if mean_nll < 50.0 else float(math.exp(50.0))
    return {"tokens_eval": int(total_toks), "nll": mean_nll, "ppl": ppl}


def evaluate_stage_e2_suite(
    model: nn.Module,
    device: torch.device,
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    tok_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH,
    seq_len: int = 512,
    batch_size: int = 32,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run full E2 benchmark & domain PPL evaluation under strict zero-grad immutability."""
    tok = Tokenizer.from_file(str(tok_path))

    def _run_all(mod: nn.Module) -> dict[str, Any]:
        blimp_m = evaluate_blimp(
            mod,
            tok,
            device=device,
            e2_dir=e2_dir,
            batch_size=batch_size,
            max_per_paradigm=(1 if smoke else None),
        )
        lambada_m = evaluate_lambada(
            mod,
            tok,
            device=device,
            e2_dir=e2_dir,
            batch_size=batch_size,
            max_examples=(4 if smoke else None),
        )
        piqa_m = evaluate_piqa(
            mod,
            tok,
            device=device,
            e2_dir=e2_dir,
            batch_size=batch_size,
            max_examples=(4 if smoke else None),
        )
        arc_m = evaluate_arc_easy(
            mod,
            tok,
            device=device,
            e2_dir=e2_dir,
            batch_size=batch_size,
            max_examples=(4 if smoke else None),
        )
        ppl_max_b = 1 if smoke else 64
        ppl_bs = 1 if smoke else 8
        ppl_seq = 32 if smoke else seq_len
        domain_ppls: dict[str, Any] = {}
        for key, fname in (
            ("val_mixed", "val.bin"),
            ("test_web_edu", "test_web_edu.bin"),
            ("test_code", "test_code.bin"),
            ("test_math", "test_math.bin"),
            ("test_chat", "test_chat.bin"),
        ):
            fp = corpus_dir / fname
            if fp.exists():
                domain_ppls[key] = evaluate_bin_ppl(
                    mod, fp, device=device, seq_len=ppl_seq, batch_size=ppl_bs, max_batches=ppl_max_b
                )
        return {
            "blimp": blimp_m,
            "lambada": lambada_m,
            "piqa": piqa_m,
            "arc_easy": arc_m,
            "heldout_ppl": domain_ppls,
        }

    metrics, guard = assert_zero_grad_eval(model, _run_all)
    metrics["zero_grad_guard"] = guard
    metrics["signed_by_model"] = SIGNED_BY_MODEL
    return metrics
