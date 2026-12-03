"""One-time frozen Qwen3-0.6B L_split=14 H_mid feature caching for ProPara and LongMemEval."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask

from imm_stage10b_wall2_qwen_text.propara_loader import (
    compute_zero_param_propara_baselines,
    load_propara_splits,
)
from imm_stage10b_wall2_qwen_text.stats_utils import (
    HMID_CACHE_DIR,
    configure_determinism,
    load_gates,
    seed_everything,
)

_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "your", "have", "has", "had",
    "was", "were", "are", "been", "being", "will", "would", "could", "should", "about",
    "there", "their", "they", "them", "then", "than", "when", "where", "which", "what",
    "who", "whom", "how", "why", "into", "onto", "upon", "just", "also", "very", "more",
    "some", "any", "all", "each", "other", "another", "much", "many", "such", "only",
    "really", "actually", "recently", "lately", "think", "thinking", "know", "want",
    "need", "like", "good", "great", "helpful", "thanks", "thank", "sure", "well",
    "way", "time", "going", "getting", "trying", "making", "doing", "still", "even",
    "most", "last", "next", "first", "new", "old", "now", "here", "yes", "yeah", "okay",
})


def load_frozen_qwen3(model_id: str, device: torch.device) -> tuple[AutoTokenizer, AutoModelForCausalLM]:
    """Load frozen Qwen3-0.6B in bfloat16 strictly from local HF cache."""
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_id, local_files_only=True, dtype=torch.bfloat16
    ).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


@torch.no_grad()
def extract_qwen_hmid_pooled(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    texts: list[str],
    *,
    l_split: int,
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Pass texts through frozen Qwen3 layers[:l_split] and mean-pool non-pad tokens -> [N, 1024] bfloat16."""
    outs: list[torch.Tensor] = []
    for s0 in range(0, len(texts), batch_size):
        chunk = texts[s0 : s0 + batch_size]
        enc = tok(
            chunk,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        input_ids = enc["input_ids"]
        attn = enc["attention_mask"]
        embeds = model.model.embed_tokens(input_ids)
        pos_ids = (attn.long().cumsum(-1) - 1).clamp_min(0)
        mask = create_causal_mask(
            config=model.config,
            inputs_embeds=embeds,
            attention_mask=attn,
            cache=None,
            position_ids=pos_ids,
        )
        pe = model.model.rotary_emb(embeds, pos_ids)
        h = embeds
        for layer in model.model.layers[:l_split]:
            h = layer(h, attention_mask=mask, position_ids=pos_ids, position_embeddings=pe)
        valid = attn.to(dtype=h.dtype).unsqueeze(-1)
        pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        outs.append(pooled.cpu().to(torch.bfloat16))
    return torch.cat(outs, dim=0)


@torch.no_grad()
def extract_qwen_token_hmid(
    model: AutoModelForCausalLM,
    prompts: list[str],
    answers: list[str] | None,
    tok: AutoTokenizer,
    *,
    l_split: int,
    q_max_len: int,
    ans_max_len: int,
    batch_size: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Extract per-item sequence H_q_mid (and H_ans_mid if answers provided) from frozen layers[:l_split]."""
    results: list[dict[str, Any]] = []
    for idx in range(0, len(prompts)):
        q_ids_list = tok(prompts[idx], truncation=True, max_length=q_max_len, add_special_tokens=False)["input_ids"]
        if answers is not None:
            a_str = answers[idx] + tok.eos_token
            a_ids_list = tok(a_str, truncation=True, max_length=ans_max_len, add_special_tokens=False)["input_ids"]
            if not a_ids_list:
                a_ids_list = [int(tok.eos_token_id)]
        else:
            a_ids_list = []
        results.append({"q_ids": q_ids_list, "ans_ids": a_ids_list})

    for s0 in range(0, len(results), batch_size):
        chunk = results[s0 : s0 + batch_size]
        seqs = [r["q_ids"] + r["ans_ids"] for r in chunk]
        max_l = max(len(s) for s in seqs)
        pad_id = int(tok.pad_token_id)
        # Right-pad sequences for clean sequence slicing of [q_ids, ans_ids]
        ids_t = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=device)
        attn_t = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            ids_t[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_t[bi, : len(s)] = 1

        embeds = model.model.embed_tokens(ids_t)
        pos_ids = torch.arange(max_l, device=device).unsqueeze(0).expand(len(chunk), -1)
        mask = create_causal_mask(
            config=model.config,
            inputs_embeds=embeds,
            attention_mask=attn_t,
            cache=None,
            position_ids=pos_ids,
        )
        pe = model.model.rotary_emb(embeds, pos_ids)
        h = embeds
        for layer in model.model.layers[:l_split]:
            h = layer(h, attention_mask=mask, position_ids=pos_ids, position_embeddings=pe)
        h_cpu = h.cpu().to(torch.bfloat16)

        for bi, r in enumerate(chunk):
            lq = len(r["q_ids"])
            la = len(r["ans_ids"])
            r["h_q_mid"] = h_cpu[bi, :lq].clone()
            r["h_q_pool"] = h_cpu[bi, :lq].float().mean(dim=0).to(torch.bfloat16)
            if la > 0:
                r["h_ans_mid"] = h_cpu[bi, lq : lq + la].clone()
            r["q_ids_t"] = torch.tensor(r["q_ids"], dtype=torch.long)
            if la > 0:
                r["ans_ids_t"] = torch.tensor(r["ans_ids"], dtype=torch.long)
            del r["q_ids"]
            del r["ans_ids"]
    return results


def _stratified_split_indices(
    items: list[dict[str, Any]],
    *,
    seed: int,
    n_train: int,
    n_val: int,
    n_test: int,
) -> tuple[list[int], list[int], list[int]]:
    """Deterministic stratified split into exact (n_train, n_val, n_test) counts."""
    rng = np.random.default_rng(int(seed))
    strata: dict[tuple[str, bool], list[int]] = defaultdict(list)
    for idx, d in enumerate(items):
        key = (str(d["question_type"]), "_abs" in str(d["question_id"]))
        strata[key].append(idx)

    total = len(items)
    assert total == n_train + n_val + n_test
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    sorted_keys = sorted(strata.keys())
    # Allocate proportionally with remainder tracking
    alloc_tr: dict[tuple[str, bool], int] = {}
    alloc_va: dict[tuple[str, bool], int] = {}
    alloc_te: dict[tuple[str, bool], int] = {}
    rem_tr, rem_va = [], []
    for k in sorted_keys:
        idxs = strata[k]
        rng.shuffle(idxs)
        n_k = len(idxs)
        exact_tr = n_k * n_train / float(total)
        exact_va = n_k * n_val / float(total)
        tr_k = int(exact_tr)
        va_k = int(exact_va)
        alloc_tr[k] = tr_k
        alloc_va[k] = va_k
        alloc_te[k] = n_k - tr_k - va_k
        rem_tr.append((exact_tr - tr_k, k))
        rem_va.append((exact_va - va_k, k))

    # Adjust train counts to exact n_train
    need_tr = n_train - sum(alloc_tr.values())
    rem_tr.sort(reverse=True)
    for _, k in rem_tr[:need_tr]:
        if alloc_te[k] > 0:
            alloc_tr[k] += 1
            alloc_te[k] -= 1

    # Adjust val counts to exact n_val
    need_va = n_val - sum(alloc_va.values())
    rem_va.sort(reverse=True)
    for _, k in rem_va:
        if need_va <= 0:
            break
        if alloc_te[k] > 0:
            alloc_va[k] += 1
            alloc_te[k] -= 1
            need_va -= 1

    for k in sorted_keys:
        idxs = strata[k]
        c_tr = alloc_tr[k]
        c_va = alloc_va[k]
        train_idx.extend(idxs[:c_tr])
        val_idx.extend(idxs[c_tr : c_tr + c_va])
        test_idx.extend(idxs[c_tr + c_va :])

    assert len(train_idx) == n_train and len(val_idx) == n_val and len(test_idx) == n_test
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0
    return sorted(train_idx), sorted(val_idx), sorted(test_idx)


def _extract_stale_candidates(
    stale_texts: list[str],
    updated_texts: list[str],
    gold_answer: str,
    question: str,
) -> list[str]:
    """Extract distinctive stale-only tokens/numbers for knowledge-update intrusion scoring."""
    if not stale_texts:
        return []
    tok_re = re.compile(r"\$?\d[\d,:./-]*|[a-zA-Z][a-zA-Z'-]{2,}")
    clean_excl = set()
    for txt in [gold_answer, question] + updated_texts:
        for m in tok_re.findall(str(txt).lower()):
            clean_excl.add(m)
    cands: list[str] = []
    seen = set()
    for txt in stale_texts:
        for m in tok_re.findall(str(txt).lower()):
            if m in clean_excl or m in _STOPWORDS or m in seen:
                continue
            # Require either digit or >=4 chars so random short words don't trigger false positives
            if any(ch.isdigit() for ch in m) or len(m) >= 4:
                seen.add(m)
                cands.append(m)
    return cands[:12]


def _build_gen_chat_prompts() -> list[tuple[str, str]]:
    """100 deterministic standalone coding/general-chat Q&A pairs for General-Chat PPL Drift %."""
    pairs = [
        ("Write a Python one-liner to reverse a string s.", "s[::-1]"),
        ("What is the time complexity of binary search on a sorted array?", "O(log n)"),
        ("In Python, which keyword defines an anonymous function?", "lambda"),
        ("What HTTP status code means Not Found?", "404"),
        ("What is the chemical symbol for gold?", "Au"),
        ("Convert binary 10110 to decimal.", "22"),
        ("Which data structure follows LIFO order?", "A stack."),
        ("What is the derivative of sin(x) with respect to x?", "cos(x)"),
        ("Write a SQL clause to filter grouped rows.", "HAVING"),
        ("What does GIL stand for in CPython?", "Global Interpreter Lock"),
    ]
    out: list[tuple[str, str]] = []
    # Expand deterministically with varied arithmetic, Python, and factual items up to 100
    for i in range(100):
        if i < len(pairs):
            out.append(pairs[i])
        elif i < 40:
            a, b = 13 + i * 3, 7 + (i % 11) * 2
            out.append((f"Compute {a} * {b} + {i}. Answer with just the number.", str(a * b + i)))
        elif i < 70:
            k = i - 40
            fn_names = ["add", "mul", "sub", "sq", "cube", "neg", "inc", "dec", "dbl", "half"]
            ops = ["a + b", "a * b", "a - b", "a * a", "a ** 3", "-a", "a + 1", "a - 1", "2 * a", "a / 2"]
            fn = fn_names[k % len(fn_names)]
            op = ops[k % len(ops)]
            sig = "a, b" if "b" in op else "a"
            out.append((f"Write a short Python function `{fn}_{k}({sig})` returning `{op}`.", f"def {fn}_{k}({sig}):\n    return {op}"))
        else:
            facts = [
                ("What planet is closest to the Sun?", "Mercury."),
                ("What is the freezing point of water in Celsius?", "0 degrees Celsius."),
                ("Which protocol secures HTTP with TLS?", "HTTPS."),
                ("In Git, which command creates a new branch and switches to it?", "git checkout -b <branch>"),
                ("What is the square root of 144?", "12."),
                ("What does JSON stand for?", "JavaScript Object Notation."),
                ("In PyTorch, which function disables gradient tracking?", "torch.no_grad()"),
                ("What is the capital of Japan?", "Tokyo."),
                ("Which sorting algorithm has O(n log n) worst-case complexity?", "Merge sort."),
                ("What is 2 to the power of 10?", "1024."),
            ]
            out.append(facts[(i - 70) % len(facts)])
    return out


def build_propara_cache(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    gates: dict[str, Any],
    device: torch.device,
) -> Path:
    t0 = time.perf_counter()
    splits = load_propara_splits()
    baselines = compute_zero_param_propara_baselines(splits)

    payload: dict[str, Any] = {
        "meta": {
            "model_id": gates["qwen_model_id"],
            "l_split": int(gates["l_split"]),
            "max_length": int(gates["propara_max_len"]),
            "raw_shas": splits["raw_shas"],
            "train_entities": splits["train_entities"],
            "held_entities": splits["held_entities"],
        },
        "baselines": baselines,
    }
    for sp in ("train", "dev", "test"):
        rows = splits[sp]
        texts = [r["text"] for r in rows]
        h_mid = extract_qwen_hmid_pooled(
            model,
            tok,
            texts,
            l_split=int(gates["l_split"]),
            max_length=int(gates["propara_max_len"]),
            batch_size=128,
            device=device,
        )
        payload[sp] = {
            "h_mid": h_mid,
            "next_state": torch.tensor([int(r["next_state"]) for r in rows], dtype=torch.long),
            "cur_state": torch.tensor([int(r["state"]) for r in rows], dtype=torch.long),
            "action_id": torch.tensor([int(r["action_id"]) for r in rows], dtype=torch.long),
            "para_ids": [str(r["para_id"]) for r in rows],
            "steps": [int(r["step"]) for r in rows],
            "participant_names": [str(r["entity"]) for r in rows],
        }

    out_path = HMID_CACHE_DIR / "propara_hmid.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"[cache_qwen_hmid] Saved {out_path} in {time.perf_counter() - t0:.2f}s", flush=True)
    return out_path


def build_longmemeval_cache(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    gates: dict[str, Any],
    device: torch.device,
) -> Path:
    t0 = time.perf_counter()
    json_path = hf_hub_download(
        repo_id="xiaowu0162/longmemeval-cleaned",
        filename="longmemeval_oracle.json",
        repo_type="dataset",
        local_files_only=True,
    )
    raw_items: list[dict[str, Any]] = json.loads(Path(json_path).read_text())
    train_idx, val_idx, test_idx = _stratified_split_indices(
        raw_items,
        seed=int(gates["lme_split_seed"]),
        n_train=int(gates["lme_n_train"]),
        n_val=int(gates["lme_n_val"]),
        n_test=int(gates["lme_n_test"]),
    )

    max_turns_per_sess = int(gates["lme_max_turns_per_session"])
    n_sessions_target = int(gates["lme_n_sessions"])

    # Deduplicate all capped turns across all 500 items
    unique_turn_texts: list[str] = []
    text_to_uid: dict[str, int] = {}
    item_own_sessions: list[list[dict[str, Any]]] = []

    for item in raw_items:
        dates = item.get("haystack_dates") or [""] * len(item["haystack_sessions"])
        own_sess = []
        for si, sess in enumerate(item["haystack_sessions"]):
            dt = str(dates[si]) if si < len(dates) else ""
            uids: list[int] = []
            has_ans_flags: list[bool] = []
            for turn in sess[:max_turns_per_sess]:
                txt = f"[{dt}] {turn['role']}: {turn['content']}"
                if txt not in text_to_uid:
                    text_to_uid[txt] = len(unique_turn_texts)
                    unique_turn_texts.append(txt)
                uids.append(text_to_uid[txt])
                has_ans_flags.append(bool(turn.get("has_answer", False)))
            own_sess.append({"uids": uids, "has_answer": has_ans_flags, "date": dt})
        item_own_sessions.append(own_sess)

    unique_turn_hmid = extract_qwen_hmid_pooled(
        model,
        tok,
        unique_turn_texts,
        l_split=int(gates["l_split"]),
        max_length=int(gates["lme_turn_max_len"]),
        batch_size=128,
        device=device,
    )

    # Build 16-session streams strictly within each split (zero cross-split filler leakage!)
    rng = np.random.default_rng(int(gates["lme_split_seed"]) + 99)

    def _build_split(split_name: str, indices: list[int]) -> list[dict[str, Any]]:
        # Pool of sessions belonging ONLY to this split
        pool: list[tuple[int, dict[str, Any]]] = []
        for oi in indices:
            for s in item_own_sessions[oi]:
                pool.append((oi, s))

        q_prompts: list[str] = []
        q_raw_texts: list[str] = []
        answers: list[str] = []
        for oi in indices:
            d = raw_items[oi]
            q_raw_texts.append(str(d["question"]))
            msg = [{"role": "user", "content": f"Based on our prior conversations, answer concisely: {d['question']}"}]
            q_prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            answers.append(str(d["answer"]))

        q_raw_hmid = extract_qwen_hmid_pooled(
            model,
            tok,
            q_raw_texts,
            l_split=int(gates["l_split"]),
            max_length=int(gates["lme_q_max_len"]),
            batch_size=64,
            device=device,
        )

        q_toks = extract_qwen_token_hmid(
            model,
            q_prompts,
            answers if split_name in ("train", "val") else None,
            tok,
            l_split=int(gates["l_split"]),
            q_max_len=int(gates["lme_q_max_len"]),
            ans_max_len=int(gates["lme_ans_max_len"]),
            batch_size=32,
            device=device,
        )

        out_items: list[dict[str, Any]] = []
        for local_i, oi in enumerate(indices):
            d = raw_items[oi]
            own = item_own_sessions[oi]
            need = max(0, n_sessions_target - len(own))
            other_pool = [s for owner, s in pool if owner != oi]
            pick_idx = rng.choice(len(other_pool), size=need, replace=(len(other_pool) < need))
            fillers = [other_pool[int(pi)] for pi in pick_idx]

            # Interleave fillers around own sessions while preserving chronological order of own sessions
            slots = list(range(n_sessions_target))
            own_positions = sorted(rng.choice(n_sessions_target, size=len(own), replace=False).tolist())
            own_pos_set = set(own_positions)
            filler_positions = [p for p in slots if p not in own_pos_set]

            ordered_sessions: list[tuple[bool, dict[str, Any]]] = [None] * n_sessions_target  # type: ignore[list-item]
            for pos, s in zip(own_positions, own):
                ordered_sessions[pos] = (True, s)
            for pos, s in zip(filler_positions, fillers):
                ordered_sessions[pos] = (False, s)

            turn_uids: list[int] = []
            turn_sess_ids: list[int] = []
            turn_is_own: list[bool] = []
            turn_has_ans: list[bool] = []
            for sess_id, (is_own_s, s_obj) in enumerate(ordered_sessions):
                for uid, ha in zip(s_obj["uids"], s_obj["has_answer"]):
                    turn_uids.append(int(uid))
                    turn_sess_ids.append(int(sess_id))
                    turn_is_own.append(bool(is_own_s))
                    turn_has_ans.append(bool(is_own_s and ha))

            # Separate GT metadata (never fed to prepare_b2_inputs!)
            ha_own_sess = [si for si, s in enumerate(own) if any(s["has_answer"])]
            stale_texts: list[str] = []
            updated_texts: list[str] = []
            if d["question_type"] == "knowledge-update" and "_abs" not in d["question_id"] and len(ha_own_sess) >= 2:
                last_ha_si = ha_own_sess[-1]
                for si in ha_own_sess[:-1]:
                    for t_idx, ha in enumerate(own[si]["has_answer"]):
                        if ha:
                            stale_texts.append(unique_turn_texts[own[si]["uids"][t_idx]])
                for t_idx, ha in enumerate(own[last_ha_si]["has_answer"]):
                    if ha:
                        updated_texts.append(unique_turn_texts[own[last_ha_si]["uids"][t_idx]])
            stale_cands = _extract_stale_candidates(stale_texts, updated_texts, str(d["answer"]), str(d["question"]))

            # Identify exact update turn positions for post-hoc X-Ray diagnostic ONLY
            update_turn_mask = [False] * len(turn_uids)
            if d["question_type"] == "knowledge-update" and len(ha_own_sess) >= 2:
                last_own_s = own[ha_own_sess[-1]]
                last_pos = own_positions[ha_own_sess[-1]]
                for idx_t, (sid, ha) in enumerate(zip(turn_sess_ids, turn_has_ans)):
                    if sid == last_pos and ha:
                        update_turn_mask[idx_t] = True

            qt = q_toks[local_i]
            item_dict: dict[str, Any] = {
                "turn_indices": torch.tensor(turn_uids, dtype=torch.long),
                "turn_session_ids": torch.tensor(turn_sess_ids, dtype=torch.long),
                "q_ids": qt["q_ids_t"],
                "h_q_mid": qt["h_q_mid"],
                "h_q_pool": q_raw_hmid[local_i].clone(),
                "gt_meta": {
                    "question_id": str(d["question_id"]),
                    "question_type": str(d["question_type"]),
                    "question": str(d["question"]),
                    "gold_answer": str(d["answer"]),
                    "is_abs": bool("_abs" in str(d["question_id"])),
                    "stale_turn_texts": stale_texts,
                    "stale_candidates": stale_cands,
                },
                "xray_meta": {
                    "turn_is_own": torch.tensor(turn_is_own, dtype=torch.bool),
                    "turn_has_ans": torch.tensor(turn_has_ans, dtype=torch.bool),
                    "turn_is_update": torch.tensor(update_turn_mask, dtype=torch.bool),
                },
            }
            if split_name in ("train", "val"):
                item_dict["ans_ids"] = qt["ans_ids_t"]
                item_dict["h_ans_mid"] = qt["h_ans_mid"]
            out_items.append(item_dict)
        return out_items

    train_items = _build_split("train", train_idx)
    val_items = _build_split("val", val_idx)
    test_items = _build_split("test", test_idx)

    # 100 standalone general-chat / coding prompts for General-Chat PPL Drift %
    gc_pairs = _build_gen_chat_prompts()
    gc_raw_qs = [q for q, _ in gc_pairs]
    gc_raw_hmid = extract_qwen_hmid_pooled(
        model,
        tok,
        gc_raw_qs,
        l_split=int(gates["l_split"]),
        max_length=int(gates["lme_q_max_len"]),
        batch_size=64,
        device=device,
    )
    gc_prompts = [
        tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for q, _ in gc_pairs
    ]
    gc_answers = [a for _, a in gc_pairs]
    gc_toks = extract_qwen_token_hmid(
        model,
        gc_prompts,
        gc_answers,
        tok,
        l_split=int(gates["l_split"]),
        q_max_len=int(gates["lme_q_max_len"]),
        ans_max_len=int(gates["lme_ans_max_len"]),
        batch_size=32,
        device=device,
    )
    for gi, gr in enumerate(gc_toks):
        gr["h_q_pool"] = gc_raw_hmid[gi].clone()

    # Compute train-only ZCA whitening operator on Train-Bridge turns for 0-param TurnRAG-Top4
    tr_turn_ids = torch.cat([it["turn_indices"] for it in train_items]).unique()
    tr_u = unique_turn_hmid[tr_turn_ids].float()
    zca_mu = tr_u.mean(dim=0)
    tr_c = tr_u - zca_mu
    cov_u = (tr_c.T @ tr_c) / float(max(tr_u.shape[0] - 1, 1))
    evals_u, evecs_u = torch.linalg.eigh(cov_u + 1e-2 * torch.eye(cov_u.shape[0]))
    zca_mat = (evecs_u @ torch.diag(evals_u.clamp_min(1e-4).rsqrt()) @ evecs_u.T).to(torch.bfloat16)

    payload = {
        "meta": {
            "model_id": gates["qwen_model_id"],
            "l_split": int(gates["l_split"]),
            "split_seed": int(gates["lme_split_seed"]),
            "counts": {"train": len(train_items), "val": len(val_items), "test": len(test_items)},
        },
        "unique_turn_hmid": unique_turn_hmid,
        "unique_turn_texts": unique_turn_texts,
        "train_zca_mu": zca_mu.to(torch.bfloat16),
        "train_zca_mat": zca_mat,
        "train": train_items,
        "val": val_items,
        "test": test_items,
        "gen_chat": gc_toks,
    }
    out_path = HMID_CACHE_DIR / "longmemeval_hmid.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"[cache_qwen_hmid] Saved {out_path} ({len(unique_turn_texts)} unique turns) in {time.perf_counter() - t0:.2f}s", flush=True)
    return out_path


def ensure_caches(device: torch.device | None = None, force: bool = False) -> tuple[Path, Path]:
    p_path = HMID_CACHE_DIR / "propara_hmid.pt"
    l_path = HMID_CACHE_DIR / "longmemeval_hmid.pt"
    if not force and p_path.is_file() and l_path.is_file():
        return p_path, l_path
    gates = load_gates()
    dev = device if device is not None else configure_determinism("cuda:0")
    seed_everything(int(gates["plumbing_seed"]))
    tok, model = load_frozen_qwen3(str(gates["qwen_model_id"]), dev)
    if force or not p_path.is_file():
        build_propara_cache(model, tok, gates, dev)
    if force or not l_path.is_file():
        build_longmemeval_cache(model, tok, gates, dev)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return p_path, l_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache frozen Qwen3-0.6B H_mid features.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    dev = configure_determinism(args.device)
    ensure_caches(dev, force=args.force)


if __name__ == "__main__":
    main()
