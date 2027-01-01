"""Stage E XL_10M IMM-PureLM Chat SFT + Built-In Zero-Grad Validation & Diagnostics Gate."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from imm_v1_36_scaling.micro_pools_1_36 import compute_aux_mse_v136, compute_beta_sparsity_loss_v136
from imm_v1_38_precursor.models_1_38 import V138_TIERS, apply_vram_fraction_from_env, build_v138_model, enforce_strict_fp32
from imm_v1_38_stage_d.phase_d2_d3_d4_chat import _compute_l2_anchor_loss, _load_chat_jsonl
from imm_v1_38_stage_d.pretrained_loader import sanitize_receipt_path
from imm_v1_38_stage_d.session_persistence import (
    advance_session_prefix,
    generate_from_session,
    init_session_state,
    load_session,
    next_token_logits_from_session,
    save_session,
)
from imm_v1_38_stage_e import SIGNED_BY_MODEL, VOCAB_SIZE_E
from imm_v1_38_stage_e.chat_session_cli import (
    DEFAULT_FALLBACK_BASE_CKPT,
    DEFAULT_TOK_PATH,
    IMM_PURELM_CANDIDATE,
    StageEPlainChatCodec,
    resolve_tok_path,
)
from imm_v1_38_stage_e.e2_evaluators import (
    _score_sequences_batched,
    assert_zero_grad_eval,
    evaluate_bin_ppl,
    evaluate_blimp,
    evaluate_piqa,
)
from imm_v1_38_stage_e.run_stage_e_general_lm import (
    _build_warmup_cosine_scheduler,
    _sample_train_batch,
    build_stage_e_optimizer,
    configure_determinism,
    resolve_device,
)
from imm_v1_38_stage_e.stage_e_corpus import atomic_write_json, utc_now_iso
from imm_v1_38_stage_f.tomography_core import (
    TomographyConfig,
    _compute_head_logits_and_shares,
    clone_prefix_state,
    instrumented_encode_prefix,
    instrumented_query_from_state,
)

DEFAULT_CHAT_CORPUS_DIR = Path("/data/imm_v1_38_stage_d_chat_corpus")
DEFAULT_STAGE_E_CORPUS_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")
DEFAULT_OUT_DIR = Path("/data/imm_v1_38_stage_e_chat_sft")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _clean_path_str(path: Path) -> str:
    """Return path sanitized of any /home/ prefix for receipt/stdout hygiene."""
    s = sanitize_receipt_path(path)
    if s.startswith("/home/"):
        parts = s.split("/", 3)
        return ("~/" + parts[3]) if len(parts) == 4 else "~"
    return s


def _slice_preserving_bos(
    full_ids: list[int],
    full_mask: list[bool],
    seq_cap: int,
    bos_id: int,
) -> tuple[list[int], list[bool]]:
    """Slice tail window ending on final assistant token while always preserving BOS_ID at index 0."""
    asst_idxs = [i for i, m in enumerate(full_mask) if m]
    end_i = (asst_idxs[-1] + 1) if asst_idxs else len(full_ids)
    if end_i > len(full_ids):
        end_i = len(full_ids)
    if end_i <= seq_cap:
        ids = list(full_ids[:end_i])
        mask = list(full_mask[:end_i])
    elif int(full_ids[0]) == int(bos_id):
        keep_tail = seq_cap - 1
        start_i = end_i - keep_tail
        if start_i < 1:
            start_i = 1
        ids = [full_ids[0]] + full_ids[start_i:end_i]
        mask = [full_mask[0]] + full_mask[start_i:end_i]
    else:
        start_i = end_i - seq_cap
        ids = full_ids[start_i:end_i]
        mask = full_mask[start_i:end_i]
    return ids, mask


def _window_chat_example(
    enc: dict[str, Any],
    seq_cap: int,
    eos_id: int,
    bos_id: int = 1,
) -> tuple[list[int], list[bool]] | None:
    """Fit encoded chat turns into seq_cap while preserving BOS_ID=1 at index 0 and EOS in loss mask."""
    full_ids: list[int] = enc["full_ids"]
    full_mask: list[bool] = enc["assistant_only_loss_mask"]
    spans: list[dict[str, Any]] = enc["turn_spans"]

    # Hard pre-flight assertion on every assistant turn in the source encoding
    for sp in spans:
        if sp["role"] == "assistant":
            end_pos = int(sp["end"]) - 1
            if end_pos < 0 or full_ids[end_pos] != int(eos_id) or not full_mask[end_pos]:
                raise AssertionError(
                    f"Assistant turn {sp['turn_idx']} missing EOS_ID={eos_id} inside assistant_loss_mask"
                )

    if len(full_ids) <= seq_cap:
        ids, mask = list(full_ids), list(full_mask)
    elif len(spans) >= 7:
        # Preserve head turns (system + initial fact/update, always keeping BOS_ID) + tail turns
        head_budget = seq_cap // 3
        head_end = 0
        for sp in spans[:3]:
            if int(sp["end"]) <= head_budget:
                head_end = int(sp["end"])
            else:
                break
        if head_end == 0 and full_ids and int(full_ids[0]) == int(bos_id):
            head_end = 1
        tail_budget = seq_cap - head_end
        tail_start = len(full_ids)
        for sp in reversed(spans):
            cand_len = len(full_ids) - int(sp["start"])
            if cand_len <= tail_budget and int(sp["start"]) >= head_end:
                tail_start = int(sp["start"])
            else:
                break
        if tail_start < len(full_ids):
            ids = full_ids[:head_end] + full_ids[tail_start:]
            mask = full_mask[:head_end] + full_mask[tail_start:]
        else:
            ids, mask = _slice_preserving_bos(full_ids, full_mask, seq_cap=seq_cap, bos_id=bos_id)
    else:
        ids, mask = _slice_preserving_bos(full_ids, full_mask, seq_cap=seq_cap, bos_id=bos_id)

    if full_ids and int(full_ids[0]) == int(bos_id) and ids:
        if int(ids[0]) != int(bos_id):
            raise AssertionError(f"BOS_ID={bos_id} dropped during windowing")
    if len(ids) < 2 or not any(mask[1:]):
        return None
    return ids, mask


def prepare_stratified_chat_examples(
    rows: list[dict[str, Any]],
    codec: StageEPlainChatCodec,
    seq_cap: int,
    max_examples: int | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Stratify chat examples across categories and verify EOS inside assistant loss mask."""
    by_cat: dict[str, list[dict[str, Any]]] = {}
    cat_order: list[str] = []
    for r in rows:
        cat = str(r.get("category", "default"))
        if cat not in by_cat:
            by_cat[cat] = []
            cat_order.append(cat)
        by_cat[cat].append(r)

    for cat in cat_order:
        by_cat[cat].sort(key=lambda r: int(r.get("n_tokens", 999999)))

    ordered: list[dict[str, Any]] = []
    cat_pos: dict[str, int] = {cat: 0 for cat in cat_order}
    remaining = True
    while remaining:
        remaining = False
        for cat in cat_order:
            pos = cat_pos[cat]
            if pos < len(by_cat[cat]):
                ordered.append(by_cat[cat][pos])
                cat_pos[cat] = pos + 1
                remaining = True

    prepared: list[tuple[torch.Tensor, torch.Tensor]] = []
    for row in ordered:
        enc = codec.encode_chat_turns(row["turns"], add_bos=True)
        win = _window_chat_example(enc, seq_cap=seq_cap, eos_id=codec.eos_id, bos_id=codec.bos_id)
        if win is None:
            continue
        ids, mask = win
        prepared.append((torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.bool)))
        if max_examples is not None and len(prepared) >= int(max_examples):
            break
    return prepared


def _weighted_masked_sft_ce(
    logits: torch.Tensor,
    inp: torch.Tensor,
    mask: torch.Tensor,
    pad_id: int,
    eos_id: int,
    eos_loss_weight: float,
) -> torch.Tensor:
    """Assistant-only cross-entropy loss with explicit EOS up-weighting."""
    pred = logits[:, :-1, :].reshape(-1, logits.shape[-1])
    tgt = inp[:, 1:].reshape(-1)
    m_flat = mask[:, 1:].reshape(-1) & (tgt != int(pad_id))
    if not bool(m_flat.any()):
        return pred[:1, 0].sum() * 0.0
    ce_tok = F.cross_entropy(pred[m_flat], tgt[m_flat], reduction="none")
    tgt_m = tgt[m_flat]
    tok_w = torch.where(
        tgt_m == int(eos_id),
        torch.full_like(ce_tok, float(eos_loss_weight)),
        torch.ones_like(ce_tok),
    )
    return (ce_tok * tok_w).sum() / tok_w.sum()


def _eval_chat_test_ppl(
    model: nn.Module,
    examples: list[tuple[torch.Tensor, torch.Tensor]],
    pad_id: int,
    device: torch.device,
) -> dict[str, Any]:
    """Compute held-out assistant-turn NLL and PPL under no_grad."""
    total_nll = 0.0
    total_toks = 0
    for seq_t, mask_t in examples:
        inp = seq_t.unsqueeze(0).to(device)
        msk = mask_t.unsqueeze(0).to(device)
        logits, _ = model.forward_lm(inp)
        pred = logits[:, :-1, :].reshape(-1, logits.shape[-1])
        tgt = inp[:, 1:].reshape(-1)
        m_flat = msk[:, 1:].reshape(-1) & (tgt != int(pad_id))
        n_val = int(m_flat.sum().item())
        if n_val > 0:
            ce_sum = F.cross_entropy(pred[m_flat], tgt[m_flat], reduction="sum")
            total_nll += float(ce_sum.item())
            total_toks += n_val
    mean_nll = float(total_nll / total_toks) if total_toks > 0 else 0.0
    capped_nll = 50.0 if mean_nll > 50.0 else mean_nll
    return {
        "examples_eval": int(len(examples)),
        "tokens_eval": int(total_toks),
        "nll": mean_nll,
        "ppl": float(math.exp(capped_nll)),
    }


def _eval_blimp_subset(
    model: nn.Module,
    codec: StageEPlainChatCodec,
    e2_dir: Path,
    device: torch.device,
    *,
    smoke: bool,
    max_per_paradigm: int,
) -> dict[str, Any]:
    if not smoke:
        mpp = None if int(max_per_paradigm) <= 0 else int(max_per_paradigm)
        return evaluate_blimp(model, codec.tok, device=device, e2_dir=e2_dir, batch_size=16, max_per_paradigm=mpp)

    blimp_p = e2_dir / "blimp.jsonl"
    seen_p: set[str] = set()
    good_seqs: list[list[int]] = []
    bad_seqs: list[list[int]] = []
    with blimp_p.open("r", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            p_name = str(r["paradigm"])
            if p_name in seen_p:
                continue
            seen_p.add(p_name)
            good_seqs.append([codec.bos_id] + codec.encode(str(r["sentence_good"])))
            bad_seqs.append([codec.bos_id] + codec.encode(str(r["sentence_bad"])))
            if len(good_seqs) >= 6:
                break
    sc_g = _score_sequences_batched(model, good_seqs, [1] * len(good_seqs), device=device, batch_size=6)
    sc_b = _score_sequences_batched(model, bad_seqs, [1] * len(bad_seqs), device=device, batch_size=6)
    hits = sum(1 for (lg, _), (lb, _) in zip(sc_g, sc_b) if lg > lb)
    n = len(good_seqs) if good_seqs else 1
    return {
        "paradigm_count": int(len(good_seqs)),
        "pair_count": int(len(good_seqs)),
        "macro_accuracy": float(hits / float(n)),
        "micro_accuracy": float(hits / float(n)),
    }


def _select_eval_chat_rows(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Select short/medium multi-turn held-out rows stratified across categories."""
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if len(r.get("turns", [])) < 2:
            continue
        by_cat.setdefault(str(r.get("category", "default")), []).append(r)
    for cat in by_cat:
        by_cat[cat].sort(key=lambda r: int(r.get("n_tokens", 999999)))

    selected: list[dict[str, Any]] = []
    cats = sorted(by_cat.keys())
    pos = {c: 0 for c in cats}
    while len(selected) < int(limit):
        progressed = False
        for c in cats:
            idx = pos[c]
            if idx < len(by_cat[c]):
                selected.append(by_cat[c][idx])
                pos[c] = idx + 1
                progressed = True
                if len(selected) >= int(limit):
                    break
        if not progressed:
            break
    return selected


def _eval_chat_eos_and_transcripts(
    model: nn.Module,
    codec: StageEPlainChatCodec,
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    device: torch.device,
    *,
    smoke: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    n_eos_prompts = 4 if smoke else 32
    max_new_eos = 16 if smoke else 96
    max_new_tr = 16 if smoke else 96

    eos_rows = _select_eval_chat_rows(val_rows, n_eos_prompts)
    eos_hits = 0
    for r in eos_rows:
        prompt_turns = r["turns"][:-1]
        p_ids = codec.encode_chat_prompt(prompt_turns, add_bos=True)
        if len(p_ids) > 384:
            p_ids = [codec.bos_id] + p_ids[-383:]
        p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        out_ids = model.generate(p_t, max_new_tokens=max_new_eos, eos_token_id=codec.eos_id, temperature=0.0)
        gen_list = [int(t) for t in out_ids[0, p_t.shape[1] :].tolist()]
        if codec.eos_id in gen_list:
            eos_hits += 1
    eos_rate = float(eos_hits / float(len(eos_rows))) if eos_rows else 0.0

    # Generate >= 6 real multi-turn transcripts from held-out prompts (zero hardcoded replies)
    cand_rows = [r for r in test_rows if len([t for t in r.get("turns", []) if t["role"] == "user"]) >= 2]
    if len(cand_rows) < 6:
        cand_rows = cand_rows + [r for r in val_rows if r not in cand_rows]
    tr_rows = _select_eval_chat_rows(cand_rows, 6)
    transcripts: list[dict[str, Any]] = []
    for idx, r in enumerate(tr_rows):
        turns = r["turns"]
        user_turns = [t["content"].strip() for t in turns if t["role"] == "user"]
        sys_turns = [t["content"].strip() for t in turns if t["role"] == "system"]
        u1 = user_turns[0] if user_turns else ""
        u2 = user_turns[1] if len(user_turns) > 1 else "Can you briefly summarize your previous point?"

        if sys_turns:
            p1_ids = codec.encode_chat_prompt(
                [{"role": "system", "content": sys_turns[0]}, {"role": "user", "content": u1}],
                add_bos=True,
            )
        else:
            p1_ids = codec.encode_user_turn_prompt(u1, is_first_turn=True)
        if len(p1_ids) > 256:
            p1_ids = [codec.bos_id] + p1_ids[-255:]
        b_sess = init_session_state(model, torch.tensor([p1_ids], dtype=torch.long, device=device))
        g1, b_sess = generate_from_session(
            model, b_sess, prompt_ids=None, max_new_tokens=max_new_tr, eos_token_id=codec.eos_id, temperature=0.0
        )
        g1_list = [int(t) for t in g1[0].tolist()]
        eos1 = codec.eos_id in g1_list
        if not eos1 and g1_list:
            _, b_sess = advance_session_prefix(model, b_sess, torch.tensor([[g1_list[-1], codec.eos_id]], dtype=torch.long, device=device))
        else:
            _, b_sess = advance_session_prefix(model, b_sess, torch.tensor([[codec.eos_id]], dtype=torch.long, device=device))
        r1 = codec.decode_until_eos(g1_list).strip()

        p2_ids = codec.encode_user_turn_prompt(u2, is_first_turn=False)
        if len(p2_ids) > 192:
            p2_ids = p2_ids[-192:]
        g2, b_sess = generate_from_session(
            model,
            b_sess,
            prompt_ids=torch.tensor([p2_ids], dtype=torch.long, device=device),
            max_new_tokens=max_new_tr,
            eos_token_id=codec.eos_id,
            temperature=0.0,
        )
        g2_list = [int(t) for t in g2[0].tolist()]
        r2 = codec.decode_until_eos(g2_list).strip()
        rid = str(r.get("id", f"heldout_{idx}"))
        rcat = str(r.get("category", "unknown"))
        transcripts.append(
            {
                "id": rid,
                "label": f"{rcat} ({rid})",
                "category": rcat,
                "turns": [
                    {"role": "user", "content": u1},
                    {"role": "assistant", "content": r1, "eos_stopped": bool(eos1)},
                    {"role": "user", "content": u2},
                    {"role": "assistant", "content": r2, "eos_stopped": bool(codec.eos_id in g2_list)},
                ],
            }
        )

    return {
        "n_prompts": int(len(eos_rows)),
        "eos_hits": int(eos_hits),
        "eos_rate": eos_rate,
        "max_new_tokens": int(max_new_eos),
    }, transcripts


def _score_session_candidate_nll(
    model: nn.Module,
    bundle: dict[str, Any],
    cand_ids: list[int],
    device: torch.device,
) -> float:
    cur = bundle
    total_nll = 0.0
    for tid in cand_ids:
        lg = next_token_logits_from_session(model, cur)
        lp = F.log_softmax(lg, dim=-1)
        total_nll += float(-lp[0, int(tid)].item())
        _, cur = advance_session_prefix(model, cur, torch.tensor([[int(tid)]], dtype=torch.long, device=device))
    return float(total_nll / float(len(cand_ids))) if cand_ids else 0.0


def _eval_p3_multiturn_recall_and_overwrite(
    model: nn.Module,
    codec: StageEPlainChatCodec,
    device: torch.device,
    *,
    smoke: bool,
) -> dict[str, Any]:
    n_dist = 2 if smoke else 6
    max_tok = 16 if smoke else 32
    p1 = codec.encode_chat_prompt(
        [
            {"role": "system", "content": "Track entity locations accurately across turns."},
            {"role": "user", "content": "Record fact: VaultKey is currently amber."},
            {"role": "assistant", "content": "Noted: VaultKey is amber."},
            {"role": "user", "content": "Note: Keep track of session updates carefully."},
            {"role": "assistant", "content": "Understood."},
        ],
        add_bos=True,
    )
    b = init_session_state(model, torch.tensor([p1], dtype=torch.long, device=device))
    for di in range(n_dist):
        d_ids = codec.encode(f"\nUser: Distractor note {di}: weather is calm.\nAssistant: Acknowledged.") + [codec.eos_id]
        _, b = advance_session_prefix(model, b, torch.tensor([d_ids], dtype=torch.long, device=device))

    ov_ids = codec.encode("\nUser: Update: VaultKey moved from amber to cobalt.\nAssistant: Updated: VaultKey is now cobalt.") + [codec.eos_id]
    _, b = advance_session_prefix(model, b, torch.tensor([ov_ids], dtype=torch.long, device=device))
    for di in range(n_dist):
        d_ids = codec.encode(f"\nUser: Distractor note {di + n_dist}: archive logged.\nAssistant: Acknowledged.") + [codec.eos_id]
        _, b = advance_session_prefix(model, b, torch.tensor([d_ids], dtype=torch.long, device=device))

    q_ids = codec.encode_user_turn_prompt("What is VaultKey now?", is_first_turn=False)
    _, b_q = advance_session_prefix(model, b, torch.tensor([q_ids], dtype=torch.long, device=device))
    nll_v1 = _score_session_candidate_nll(model, b_q, codec.encode(" amber"), device)
    nll_v2 = _score_session_candidate_nll(model, b_q, codec.encode(" cobalt"), device)
    gen_ids, _ = generate_from_session(
        model, b_q, prompt_ids=None, max_new_tokens=max_tok, eos_token_id=codec.eos_id, temperature=0.0
    )
    gen_txt = codec.decode_until_eos([int(x) for x in gen_ids[0].tolist()]).strip()
    return {
        "nll_v1_old": float(nll_v1),
        "nll_v2_new": float(nll_v2),
        "overwrite_v2_gt_v1": bool(nll_v2 < nll_v1),
        "generated_reply": gen_txt,
        "exact_cobalt_in_reply": bool("cobalt" in gen_txt.lower()),
    }


def _eval_session_persistence_exact_diff(
    model: nn.Module,
    codec: StageEPlainChatCodec,
    device: torch.device,
) -> dict[str, Any]:
    p_a = torch.tensor([[codec.bos_id] + codec.encode("User: Alpha = 1.\nAssistant: Noted.") + [codec.eos_id]], dtype=torch.long, device=device)
    p_b = torch.tensor([codec.encode("\nUser: Recall Alpha?\nAssistant:")], dtype=torch.long, device=device)
    bundle = init_session_state(model, p_a)
    with tempfile.TemporaryDirectory() as tmpd:
        sess_p = Path(tmpd) / "exact_test.pt"
        save_session(model, bundle, sess_p)
        reloaded = load_session(model, sess_p, device)

    _, lg_mem, _ = generate_from_session(
        model, bundle, prompt_ids=p_b, max_new_tokens=4, eos_token_id=None, temperature=0.0, return_logits=True
    )
    _, lg_rel, next_b = generate_from_session(
        model, reloaded, prompt_ids=p_b, max_new_tokens=4, eos_token_id=None, temperature=0.0, return_logits=True
    )
    diff = float(torch.linalg.vector_norm((lg_mem - lg_rel).reshape(-1), ord=float("inf")).item())
    return {
        "session_persistence_exact_diff": diff,
        "o1_state_bytes": int(next_b["o1_state_bytes"]),
        "bit_exact": bool(diff == 0.0),
    }


def _compute_stationary_l0_means(
    model: nn.Module,
    mm_val: np.memmap,
    pad_id: int,
    device: torch.device,
    *,
    smoke: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute F13 stationary L0 mean vectors (h_l0 and s_rot) over val.bin under torch.no_grad()."""
    was_training = bool(model.training)
    model.eval()
    n_seqs = 2 if smoke else 16
    seq_len = 32 if smoke else 256
    stride = int(mm_val.size) // (n_seqs + 1)
    if stride < seq_len:
        stride = seq_len
    seqs: list[np.ndarray] = []
    for idx in range(n_seqs):
        start = idx * stride
        if start + seq_len > int(mm_val.size):
            start = int(mm_val.size) - seq_len
        seqs.append(np.asarray(mm_val[start : start + seq_len], dtype=np.int64))
    xb = torch.from_numpy(np.stack(seqs, axis=0)).to(device)
    with torch.no_grad():
        valid_tok = xb != int(pad_id)
        emb_seq = model.emb(xb) * valid_tok.unsqueeze(-1).to(dtype=model.emb.weight.dtype)
        h_stem = model.stem(emb_seq, valid_tok)
        h_l0, s_rot = model.l0_rot(h_stem, valid_tok, init_state=None)
        mean_h_l0 = h_l0.mean(dim=(0, 1)).to(dtype=torch.float32).cpu().contiguous()
        mean_s_rot = s_rot.mean(dim=0).to(dtype=torch.float32).cpu().contiguous()
    if was_training:
        model.train()
    return mean_h_l0, mean_s_rot


def _eval_f13_l0_wipe_recovery(
    model: nn.Module,
    codec: StageEPlainChatCodec,
    stationary_mean_l0: torch.Tensor,
    stationary_mean_srot: torch.Tensor,
    device: torch.device,
    *,
    smoke: bool,
) -> dict[str, Any]:
    """Verify F13 stationary_mean_l0 rescues cold L0-wipe NLL on chat-tuned checkpoint."""
    lag = 16 if smoke else 128
    fact_ids = [codec.bos_id] + codec.encode("User: Remember KeyAlpha is amber.\nAssistant: Noted.") + [codec.eos_id]
    filler_unit = codec.encode("\nUser: The breeze moves across the quiet valley today.\nAssistant: Acknowledged.") + [codec.eos_id]
    filler: list[int] = []
    while len(filler) < lag:
        filler.extend(filler_unit)
    filler = filler[:lag]

    q_pfx = codec.encode("\nUser: What is KeyAlpha?\nAssistant:")
    ans_ids = codec.encode(" amber")
    if not ans_ids:
        ans_ids = [4]

    pfx_t = torch.tensor([fact_ids + filler], dtype=torch.long, device=device)
    q_t = torch.tensor([q_pfx + ans_ids], dtype=torch.long, device=device)
    start_pos = len(q_pfx)

    def _target_nll(logits: torch.Tensor) -> float:
        pred = logits[0, start_pos - 1 : -1, :]
        tgt = q_t[0, start_pos:]
        return float(F.cross_entropy(pred, tgt).item())

    st_intact = instrumented_encode_prefix(
        model, pfx_t, TomographyConfig(mode="intact", record_per_token_cabinet=False, skip_logits=True)
    )
    lg_intact, _ = instrumented_query_from_state(
        model, q_t, clone_prefix_state(st_intact), TomographyConfig(mode="intact", record_per_token_cabinet=False, compute_organ_logits=False)
    )
    nll_intact = _target_nll(lg_intact)

    lg_cold, tr_cold = instrumented_query_from_state(
        model, q_t, clone_prefix_state(st_intact), TomographyConfig(mode="l1_only_l0_wiped", record_per_token_cabinet=False, compute_organ_logits=False)
    )
    nll_cold = _target_nll(lg_cold)

    mean_l0_exp = stationary_mean_l0.to(device=device, dtype=tr_cold["h_l0"].dtype).view(1, 1, -1).expand_as(tr_cold["h_l0"])
    ld_stat = _compute_head_logits_and_shares(
        model,
        tr_cold["h_stem"],
        mean_l0_exp,
        tr_cold["h_l1"],
        torch.zeros_like(tr_cold["h_stem"]),
        tr_cold["per_layer"][-1]["raw_delta_l1"],
        compute_organ_logits=False,
    )
    nll_stat_l0 = _target_nll(ld_stat["logits_final"])

    st_msrot = clone_prefix_state(st_intact)
    st_msrot["s_rot"] = stationary_mean_srot.to(device=device, dtype=st_msrot["s_rot"].dtype).unsqueeze(0).clone()
    lg_msrot, tr_msrot = instrumented_query_from_state(
        model, q_t, st_msrot, TomographyConfig(mode="intact", record_per_token_cabinet=False, compute_organ_logits=False)
    )
    nll_stat_srot = _target_nll(lg_msrot)

    # CLI-aligned F13 recovery: stationary_mean_srot + 0.5 * stationary_mean_l0 blend on wiped L0
    mean_l0_blend = 0.5 * tr_msrot["h_l0"] + 0.5 * stationary_mean_l0.to(
        device=device, dtype=tr_msrot["h_l0"].dtype
    ).view(1, 1, -1).expand_as(tr_msrot["h_l0"])
    ld_cli_rec = _compute_head_logits_and_shares(
        model,
        tr_msrot["h_stem"],
        mean_l0_blend,
        tr_msrot["h_l1"],
        tr_msrot["per_layer"][-1]["raw_delta_l0"],
        tr_msrot["per_layer"][-1]["raw_delta_l1"],
        compute_organ_logits=False,
    )
    nll_cli_rec = _target_nll(ld_cli_rec["logits_final"])

    return {
        "lag_tokens": int(lag),
        "modes_nll": {
            "cold_zero_l0": float(nll_cold),
            "stationary_mean_l0": float(nll_stat_l0),
            "stationary_mean_srot": float(nll_stat_srot),
            "stationary_mean_srot_plus_l0": float(nll_cli_rec),
            "intact": float(nll_intact),
        },
        "stationary_mean_l0_rescues": bool(nll_stat_l0 < nll_cold and nll_cli_rec < nll_cold),
        "recovery_nats": float(nll_cold - nll_stat_l0),
    }


def run_chat_sft(
    *,
    base_ckpt: Path,
    chat_corpus_dir: Path,
    stage_e_corpus_dir: Path,
    tok_path: Path,
    out_dir: Path,
    steps: int = 1536,
    batch_size: int = 2,
    grad_accum: int = 2,
    seq_cap: int = 512,
    lr_mult: float = 0.12,
    replay_mix: float = 0.30,
    lambda_anchor: float = 0.001,
    eos_loss_weight: float = 4.0,
    seed: int = 101,
    tier: str = "XL_10M",
    device_str: str = "auto",
    smoke: bool = False,
    e2_blimp_per_paradigm: int = 15,
    e2_piqa_max: int = 500,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    configure_determinism(int(seed))
    enforce_strict_fp32()

    dev = resolve_device(device_str)
    if dev.type == "cuda":
        apply_vram_fraction_from_env(dev)

    if smoke:
        eff_steps = 2
        eff_bs = 1
        eff_ga = 1
        eff_seq_cap = 48
        eff_replay_seq = 32
        max_train_rows = 16
        max_test_chat = 4
        val_ppl_batches = 2
        val_ppl_seq = 32
    else:
        eff_steps = int(steps)
        eff_bs = int(batch_size)
        eff_ga = int(grad_accum) if int(grad_accum) > 0 else 1
        eff_seq_cap = int(seq_cap)
        eff_replay_seq = int(seq_cap)
        max_train_rows = None
        max_test_chat = None
        val_ppl_batches = 32
        val_ppl_seq = int(seq_cap)

    out_dir.mkdir(parents=True, exist_ok=True)
    tok_resolved = resolve_tok_path(tok_path)
    codec = StageEPlainChatCodec(tok_resolved)
    if int(codec.eos_id) == int(codec.pad_id):
        raise AssertionError(f"Pre-flight failure: EOS_ID ({codec.eos_id}) == PAD_ID ({codec.pad_id})")

    if not base_ckpt.exists():
        raise FileNotFoundError(f"Base checkpoint not found: {base_ckpt}")
    base_ckpt_sha256 = _sha256_file(base_ckpt)
    raw_ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    if not isinstance(raw_ck, dict):
        raise RuntimeError(f"Unexpected checkpoint format in {base_ckpt}")
    sd = raw_ck.get("model_state_dict", raw_ck.get("model", raw_ck))
    if not isinstance(sd, dict):
        raise RuntimeError(f"Missing model state_dict in {base_ckpt}")

    model = build_v138_model(
        IMM_PURELM_CANDIDATE,
        tier_name=tier,
        device=dev,
        vocab_size=VOCAB_SIZE_E,
        enforce_band=False,
    )
    model.load_state_dict(sd, strict=True)
    strict_load_ok = True

    e2_dir = stage_e_corpus_dir / "benchmarks_e2"
    mm_train = np.memmap(stage_e_corpus_dir / "train.bin", dtype=np.uint16, mode="r")
    mm_val = np.memmap(stage_e_corpus_dir / "val.bin", dtype=np.uint16, mode="r")
    val_bin_path = stage_e_corpus_dir / "val.bin"
    test_chat_bin_path = stage_e_corpus_dir / "test_chat.bin"

    tr_rows = _load_chat_jsonl("train", limit=max_train_rows, corpus_dir=chat_corpus_dir)
    val_rows = _load_chat_jsonl("val", limit=(12 if smoke else None), corpus_dir=chat_corpus_dir)
    te_rows = _load_chat_jsonl("test", limit=max_test_chat, corpus_dir=chat_corpus_dir)

    tr_data = prepare_stratified_chat_examples(tr_rows, codec, seq_cap=eff_seq_cap, max_examples=(12 if smoke else None))
    te_chat_data = prepare_stratified_chat_examples(te_rows, codec, seq_cap=(64 if smoke else eff_seq_cap))
    if not tr_data or not te_chat_data:
        raise RuntimeError("Empty chat training or test dataset after tokenization")

    # Pre-SFT zero-grad baseline evaluation
    if hasattr(model, "use_grad_ckpt"):
        model.use_grad_ckpt = False

    def _run_pre_eval(mod: nn.Module) -> dict[str, Any]:
        val_m = evaluate_bin_ppl(mod, val_bin_path, device=dev, seq_len=val_ppl_seq, batch_size=(1 if smoke else 4), max_batches=val_ppl_batches)
        test_chat_m = _eval_chat_test_ppl(mod, te_chat_data, pad_id=codec.pad_id, device=dev)
        test_chat_bin_m = (
            evaluate_bin_ppl(mod, test_chat_bin_path, device=dev, seq_len=val_ppl_seq, batch_size=(1 if smoke else 4), max_batches=val_ppl_batches)
            if test_chat_bin_path.exists()
            else {"ppl": 0.0, "nll": 0.0, "tokens_eval": 0}
        )
        blimp_m = _eval_blimp_subset(mod, codec, e2_dir, dev, smoke=smoke, max_per_paradigm=e2_blimp_per_paradigm)
        piqa_n = 4 if smoke else (None if int(e2_piqa_max) <= 0 else int(e2_piqa_max))
        piqa_m = evaluate_piqa(mod, codec.tok, device=dev, e2_dir=e2_dir, batch_size=(4 if smoke else 16), max_examples=piqa_n)
        return {
            "val_mixed": val_m,
            "test_chat": test_chat_m,
            "stage_e_test_chat_bin": test_chat_bin_m,
            "blimp": blimp_m,
            "piqa": piqa_m,
        }

    pre_metrics, pre_zg = assert_zero_grad_eval(model, _run_pre_eval)

    # SFT training setup
    with torch.no_grad():
        anchor_params = [(p, p.data.clone()) for p in model.parameters() if p.requires_grad]

    if hasattr(model, "use_grad_ckpt"):
        model.use_grad_ckpt = bool(dev.type == "cuda")

    peak_lr = float(V138_TIERS[tier]["lr_base"]) * float(lr_mult)
    opt = build_stage_e_optimizer(model, lr_base=peak_lr, weight_decay=0.01, fix_l0_ff2_mup=True)
    sched = _build_warmup_cosine_scheduler(opt, total_steps=eff_steps, warmup_frac=0.10, min_lr_ratio=0.10)
    is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0

    rng = np.random.default_rng(int(seed) * 9973 + 41)
    step_losses: list[float] = []
    t_train0 = time.perf_counter()
    model.train()

    for _step_idx in range(eff_steps):
        opt.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        for _ in range(eff_ga):
            idxs = rng.integers(0, len(tr_data), size=eff_bs)
            batch = [tr_data[int(i)] for i in idxs]
            mlen = 0
            for seq_t, _ in batch:
                if int(seq_t.shape[0]) > mlen:
                    mlen = int(seq_t.shape[0])
            inp = torch.full((eff_bs, mlen), int(codec.pad_id), dtype=torch.long, device=dev)
            msk = torch.zeros((eff_bs, mlen), dtype=torch.bool, device=dev)
            for bi, (seq_t, m_t) in enumerate(batch):
                n_tok = int(seq_t.shape[0])
                inp[bi, :n_tok] = seq_t.to(dev)
                msk[bi, :n_tok] = m_t.to(dev)

            lg, _ = model.forward_lm(inp)
            ce_sft = _weighted_masked_sft_ce(
                lg, inp, msk, pad_id=codec.pad_id, eos_id=codec.eos_id, eos_loss_weight=float(eos_loss_weight)
            )
            aux_sft = (
                compute_aux_mse_v136(model, 0.15, 0.0) + 3.0 * compute_beta_sparsity_loss_v136(model)
                if is_imm
                else ce_sft.new_zeros(())
            )

            if float(replay_mix) > 0.0:
                xb_rep = _sample_train_batch(mm_train, eff_bs, eff_replay_seq, rng, dev)
                lg_rep, _ = model.forward_lm(xb_rep)
                pred_r = lg_rep[:, :-1, :].reshape(-1, lg_rep.shape[-1])
                tgt_r = xb_rep[:, 1:].reshape(-1)
                ce_rep = F.cross_entropy(pred_r, tgt_r)
                aux_rep = (
                    compute_aux_mse_v136(model, 0.15, 0.0) + 3.0 * compute_beta_sparsity_loss_v136(model)
                    if is_imm
                    else ce_sft.new_zeros(())
                )
                mix = float(replay_mix)
                loss = (1.0 - mix) * (ce_sft + aux_sft) + mix * (ce_rep + aux_rep)
            else:
                loss = ce_sft + aux_sft

            loss = loss + _compute_l2_anchor_loss(anchor_params, float(lambda_anchor), loss)
            if not bool(torch.isfinite(loss).all().item()):
                raise RuntimeError("Non-finite SFT loss encountered")
            (loss / float(eff_ga)).backward()
            step_loss_val += float(loss.item()) / float(eff_ga)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step_losses.append(step_loss_val)

    train_wall_s = float(time.perf_counter() - t_train0)
    opt.zero_grad(set_to_none=True)
    del anchor_params, opt, sched
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if hasattr(model, "use_grad_ckpt"):
        model.use_grad_ckpt = False
    model.eval()

    # Compute F13 stationary L0 mean vectors under torch.no_grad() and save checkpoint atomically
    stationary_mean_l0, stationary_mean_srot = _compute_stationary_l0_means(
        model, mm_val, pad_id=codec.pad_id, device=dev, smoke=smoke
    )
    sft_ckpt_path = out_dir / "xl10m_imm_chat_sft.pt"
    cpu_sd = {k: v.cpu() for k, v in model.state_dict().items()}
    ckpt_payload = {
        "schema": "imm_v1_38_stage_e_chat_sft_ckpt_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "tier": tier,
        "arm": "IMM-PureLM",
        "candidate": IMM_PURELM_CANDIDATE,
        "vocab_size": VOCAB_SIZE_E,
        "pad_id": int(codec.pad_id),
        "bos_id": int(codec.bos_id),
        "eos_id": int(codec.eos_id),
        "model_stage": "chat_sft",
        "base_ckpt_path": _clean_path_str(base_ckpt),
        "base_ckpt_sha256": base_ckpt_sha256,
        "steps": int(eff_steps),
        "seed": int(seed),
        "model": cpu_sd,
        "stationary_mean_l0": stationary_mean_l0,
        "stationary_mean_srot": stationary_mean_srot,
    }
    _atomic_torch_save(sft_ckpt_path, ckpt_payload)
    sft_ckpt_sha256 = _sha256_file(sft_ckpt_path)

    # Built-in Post-SFT Validation & Diagnostics Gate under strict zero-grad immutability
    def _run_post_eval(mod: nn.Module) -> dict[str, Any]:
        val_m = evaluate_bin_ppl(mod, val_bin_path, device=dev, seq_len=val_ppl_seq, batch_size=(1 if smoke else 4), max_batches=val_ppl_batches)
        test_chat_m = _eval_chat_test_ppl(mod, te_chat_data, pad_id=codec.pad_id, device=dev)
        test_chat_bin_m = (
            evaluate_bin_ppl(mod, test_chat_bin_path, device=dev, seq_len=val_ppl_seq, batch_size=(1 if smoke else 4), max_batches=val_ppl_batches)
            if test_chat_bin_path.exists()
            else {"ppl": 0.0, "nll": 0.0, "tokens_eval": 0}
        )
        blimp_m = _eval_blimp_subset(mod, codec, e2_dir, dev, smoke=smoke, max_per_paradigm=e2_blimp_per_paradigm)
        piqa_n = 4 if smoke else (None if int(e2_piqa_max) <= 0 else int(e2_piqa_max))
        piqa_m = evaluate_piqa(mod, codec.tok, device=dev, e2_dir=e2_dir, batch_size=(4 if smoke else 16), max_examples=piqa_n)
        eos_m, transcripts = _eval_chat_eos_and_transcripts(mod, codec, val_rows, te_rows, dev, smoke=smoke)
        p3_m = _eval_p3_multiturn_recall_and_overwrite(mod, codec, dev, smoke=smoke)
        sess_m = _eval_session_persistence_exact_diff(mod, codec, dev)
        f13_m = _eval_f13_l0_wipe_recovery(mod, codec, stationary_mean_l0, stationary_mean_srot, dev, smoke=smoke)
        return {
            "val_mixed": val_m,
            "test_chat": test_chat_m,
            "stage_e_test_chat_bin": test_chat_bin_m,
            "blimp": blimp_m,
            "piqa": piqa_m,
            "eos": eos_m,
            "sample_transcripts": transcripts,
            "p3_multiturn_recall_and_overwrite": p3_m,
            "session_persistence": sess_m,
            "f13_l0_wipe_recovery": f13_m,
        }

    post_metrics, post_zg = assert_zero_grad_eval(model, _run_post_eval)

    pre_val_ppl = float(pre_metrics["val_mixed"]["ppl"])
    post_val_ppl = float(post_metrics["val_mixed"]["ppl"])
    val_forgetting_pct = 100.0 * (post_val_ppl - pre_val_ppl) / (pre_val_ppl + 1e-8)

    pre_chat_ppl = float(pre_metrics["test_chat"]["ppl"])
    post_chat_ppl = float(post_metrics["test_chat"]["ppl"])
    test_chat_ppl_delta_pct = 100.0 * (post_chat_ppl - pre_chat_ppl) / (pre_chat_ppl + 1e-8)

    blimp_pre = float(pre_metrics["blimp"]["macro_accuracy"])
    blimp_post = float(post_metrics["blimp"]["macro_accuracy"])
    blimp_delta_pts = (blimp_post - blimp_pre) * 100.0

    piqa_pre = float(pre_metrics["piqa"]["acc_norm"])
    piqa_post = float(post_metrics["piqa"]["acc_norm"])
    piqa_delta_pts = (piqa_post - piqa_pre) * 100.0

    eos_rate = float(post_metrics["eos"]["eos_rate"])
    sess_diff = float(post_metrics["session_persistence"]["session_persistence_exact_diff"])
    o1_bytes = int(post_metrics["session_persistence"]["o1_state_bytes"])
    f13_rescues = bool(post_metrics["f13_l0_wipe_recovery"]["stationary_mean_l0_rescues"])
    p3_overwrite_ok = bool(post_metrics["p3_multiturn_recall_and_overwrite"]["overwrite_v2_gt_v1"])

    gates = {
        "val_mixed_forgetting_le_10pct": bool(val_forgetting_pct <= 10.0),
        "test_chat_ppl_improved": bool(test_chat_ppl_delta_pct < 0.0),
        "eos_rate_ge_0_90": bool(eos_rate >= 0.90),
        "blimp_delta_ge_minus2pts": bool(blimp_delta_pts >= -2.0),
        "piqa_delta_ge_minus2pts": bool(piqa_delta_pts >= -2.0),
        "p3_overwrite_v2_gt_v1": p3_overwrite_ok,
        "session_persistence_exact_0": bool(sess_diff == 0.0 and (tier != "XL_10M" or o1_bytes == 83624)),
        "f13_stationary_mean_l0_rescues": f13_rescues,
        "zero_grad_enforced": bool(pre_zg["zero_grad_verified"] and post_zg["zero_grad_verified"]),
        "transcripts_ge_6": bool(len(post_metrics["sample_transcripts"]) >= 6),
    }

    gates_passed = bool(all(gates.values()))
    f13_modes = post_metrics["f13_l0_wipe_recovery"]["modes_nll"]

    report = {
        "schema": "imm_v1_38_stage_e_chat_sft_report_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "smoke": bool(smoke),
        "device": str(dev),
        "tier": tier,
        "arm": "IMM-PureLM",
        "model_label": f"{tier} IMM-PureLM",
        "candidate": IMM_PURELM_CANDIDATE,
        "preflight": {
            "eos_id": int(codec.eos_id),
            "pad_id": int(codec.pad_id),
            "bos_id": int(codec.bos_id),
            "eos_ne_pad": bool(codec.eos_id != codec.pad_id),
            "eos_in_assistant_loss_mask_verified": True,
            "bos_preserved_in_all_examples": True,
            "strict_load": strict_load_ok,
            "base_ckpt_path": _clean_path_str(base_ckpt),
            "base_ckpt_sha256": base_ckpt_sha256,
        },
        "sft_ckpt": {
            "path": _clean_path_str(sft_ckpt_path),
            "sha256": sft_ckpt_sha256,
            "stationary_mean_l0_shape": list(stationary_mean_l0.shape),
            "stationary_mean_srot_shape": list(stationary_mean_srot.shape),
        },
        "training": {
            "steps": int(eff_steps),
            "batch_size": int(eff_bs),
            "grad_accum": int(eff_ga),
            "seq_cap": int(eff_seq_cap),
            "peak_lr": float(peak_lr),
            "lr_mult": float(lr_mult),
            "replay_mix": float(replay_mix),
            "lambda_anchor": float(lambda_anchor),
            "eos_loss_weight": float(eos_loss_weight),
            "seed": int(seed),
            "train_examples": int(len(tr_data)),
            "train_wall_s": train_wall_s,
            "initial_loss": float(step_losses[0]) if step_losses else 0.0,
            "final_loss": float(step_losses[-1]) if step_losses else 0.0,
        },
        "zero_grad_enforced": bool(pre_zg["zero_grad_verified"] and post_zg["zero_grad_verified"]),
        "pre_eval_zero_grad": pre_zg,
        "post_eval_zero_grad": post_zg,
        "val_mixed_pre_ppl": pre_val_ppl,
        "val_mixed_post_ppl": post_val_ppl,
        "val_mixed_forgetting_pct": float(val_forgetting_pct),
        "test_chat_pre_ppl": pre_chat_ppl,
        "test_chat_post_ppl": post_chat_ppl,
        "test_chat_ppl_delta_pct": float(test_chat_ppl_delta_pct),
        "stage_e_test_chat_bin_pre_ppl": float(pre_metrics["stage_e_test_chat_bin"]["ppl"]),
        "stage_e_test_chat_bin_post_ppl": float(post_metrics["stage_e_test_chat_bin"]["ppl"]),
        "eos_rate": eos_rate,
        "eos_details": post_metrics["eos"],
        "blimp_acc_pre": blimp_pre,
        "blimp_acc_post": blimp_post,
        "blimp_delta_pts": float(blimp_delta_pts),
        "piqa_acc_norm_pre": piqa_pre,
        "piqa_acc_norm_post": piqa_post,
        "piqa_delta_pts": float(piqa_delta_pts),
        "p3_multiturn_recall_and_overwrite": post_metrics["p3_multiturn_recall_and_overwrite"],
        "session_persistence_exact_diff": sess_diff,
        "session_persistence_diff": sess_diff,
        "o1_state_bytes": o1_bytes,
        "f13_cold_l0_nll": float(f13_modes["cold_zero_l0"]),
        "f13_stationary_mean_nll": float(f13_modes["stationary_mean_l0"]),
        "f13_l0_wipe_recovery": post_metrics["f13_l0_wipe_recovery"],
        "sample_transcripts": post_metrics["sample_transcripts"],
        "gates": gates,
        "gates_passed": gates_passed,
        "all_gates_passed": gates_passed,
        "total_wall_s": float(time.perf_counter() - t0),
    }

    report_path = out_dir / "chat_sft_report.json"
    atomic_write_json(report_path, report)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Stage E XL_10M IMM-PureLM Chat SFT Runner")
    p.add_argument("--base-ckpt", type=Path, default=DEFAULT_FALLBACK_BASE_CKPT)
    p.add_argument("--chat-corpus-dir", type=Path, default=DEFAULT_CHAT_CORPUS_DIR)
    p.add_argument("--stage-e-corpus-dir", type=Path, default=DEFAULT_STAGE_E_CORPUS_DIR)
    p.add_argument("--tok-path", type=Path, default=DEFAULT_TOK_PATH)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--steps", type=int, default=1536)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--seq-cap", type=int, default=512)
    p.add_argument("--lr-mult", type=float, default=0.12)
    p.add_argument("--replay-mix", type=float, default=0.30)
    p.add_argument("--lambda-anchor", type=float, default=0.001)
    p.add_argument("--eos-loss-weight", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--tier", default="XL_10M")
    p.add_argument("--device", default="auto")
    p.add_argument("--e2-blimp-per-paradigm", type=int, default=15)
    p.add_argument("--e2-piqa-max", type=int, default=500)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    rep = run_chat_sft(
        base_ckpt=Path(args.base_ckpt),
        chat_corpus_dir=Path(args.chat_corpus_dir),
        stage_e_corpus_dir=Path(args.stage_e_corpus_dir),
        tok_path=Path(args.tok_path),
        out_dir=Path(args.out_dir),
        steps=int(args.steps),
        batch_size=int(args.batch_size),
        grad_accum=int(args.grad_accum),
        seq_cap=int(args.seq_cap),
        lr_mult=float(args.lr_mult),
        replay_mix=float(args.replay_mix),
        lambda_anchor=float(args.lambda_anchor),
        eos_loss_weight=float(args.eos_loss_weight),
        seed=int(args.seed),
        tier=str(args.tier),
        device_str=str(args.device),
        smoke=bool(args.smoke),
        e2_blimp_per_paradigm=int(args.e2_blimp_per_paradigm),
        e2_piqa_max=int(args.e2_piqa_max),
    )
    print(
        json.dumps(
            {
                "schema": rep["schema"],
                "signed_by_model": rep["signed_by_model"],
                "sft_ckpt": rep["sft_ckpt"]["path"],
                "sft_ckpt_sha256": rep["sft_ckpt"]["sha256"],
                "val_mixed_forgetting_pct": rep["val_mixed_forgetting_pct"],
                "test_chat_ppl_delta_pct": rep["test_chat_ppl_delta_pct"],
                "eos_rate": rep["eos_rate"],
                "session_persistence_exact_diff": rep["session_persistence_exact_diff"],
                "o1_state_bytes": rep["o1_state_bytes"],
                "zero_grad_enforced": rep["zero_grad_enforced"],
                "all_gates_passed": rep["all_gates_passed"],
                "total_wall_s": rep["total_wall_s"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
