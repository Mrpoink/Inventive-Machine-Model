"""Stage F2 Deep Internal Tomography & Polarity Geometry Probes (F9..F13) for IMM-PureLM."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_36_scaling.models_1_36 import D_STATE, K_CAB, K_STAGES, enforce_strict_fp32
from imm_v1_38_precursor.models_1_38 import _fp64_linear, _fp64_tied_logits
from imm_v1_38_stage_e.stage_e_corpus import DEFAULT_STAGE_E_CORPUS_DIR
from imm_v1_38_stage_f import SCHEMA_STAGE_F2_SUMMARY, SIGNED_BY_MODEL
from imm_v1_38_stage_f.probes_f1_f8 import _encode_batch, _load_domain_eval_batches, _load_real_texts, _seq_nll_from_logits
from imm_v1_38_stage_f.tomography_core import (
    CHECKPOINT_SPECS,
    LoadedCheckpoint,
    TomographyConfig,
    _compute_head_logits_and_shares,
    clone_prefix_state,
    decode_booth_vocabulary,
    instrumented_encode_prefix,
    instrumented_forward,
    instrumented_query_from_state,
    load_imm_purelm_checkpoint,
    run_zero_grad_verified,
    transplant_booth_into_state,
)

DEFAULT_F2_OUT_DIR = Path("/data/imm_v1_38_stage_f2_deep_geometry_out")

DEFAULT_F2_CHECKPOINTS: tuple[str, ...] = (
    "stage_e_M_1M",
    "stage_e_XL_10M_50M",
    "stage_e_XL_10M_100M",
    "stage_e_XL_10M_200M_s101",
    "stage_e_XL_10M_200M_s102",
    "stage_e_XL_10M_200M_s103",
)

XL10M_3SEED_IDS: tuple[str, ...] = (
    "stage_e_XL_10M_200M_s101",
    "stage_e_XL_10M_200M_s102",
    "stage_e_XL_10M_200M_s103",
)

# >= 56 curated antonym / inverse pairs across all 5 categories (0 <UNK> tokens on BPE16k)
CURATED_POLARITY_PAIRS: list[dict[str, str]] = [
    # (a) Boolean & Logic (12 pairs)
    {"pair_id": "bool_true_false", "category": "boolean_logic", "pos": "true", "neg": "false"},
    {"pair_id": "bool_True_False", "category": "boolean_logic", "pos": "True", "neg": "False"},
    {"pair_id": "bool_yes_no", "category": "boolean_logic", "pos": "yes", "neg": "no"},
    {"pair_id": "bool_valid_invalid", "category": "boolean_logic", "pos": "valid", "neg": "invalid"},
    {"pair_id": "bool_all_none", "category": "boolean_logic", "pos": "all", "neg": "none"},
    {"pair_id": "bool_and_or", "category": "boolean_logic", "pos": "and", "neg": "or"},
    {"pair_id": "bool_always_never", "category": "boolean_logic", "pos": "always", "neg": "never"},
    {"pair_id": "bool_same_different", "category": "boolean_logic", "pos": "same", "neg": "different"},
    {"pair_id": "bool_real_fake", "category": "boolean_logic", "pos": "real", "neg": "fake"},
    {"pair_id": "bool_equal_unequal", "category": "boolean_logic", "pos": "equal", "neg": "unequal"},
    {"pair_id": "bool_truth_lie", "category": "boolean_logic", "pos": "truth", "neg": "lie"},
    {"pair_id": "bool_correct_incorrect", "category": "boolean_logic", "pos": "correct", "neg": "incorrect"},
    # (b) Code State & Structural Inverses (14 pairs)
    {"pair_id": "code_open_close", "category": "code_structural", "pos": "open", "neg": "close"},
    {"pair_id": "code_push_pop", "category": "code_structural", "pos": "push", "neg": "pop"},
    {"pair_id": "code_lock_unlock", "category": "code_structural", "pos": "lock", "neg": "unlock"},
    {"pair_id": "code_start_stop", "category": "code_structural", "pos": "start", "neg": "stop"},
    {"pair_id": "code_add_remove", "category": "code_structural", "pos": "add", "neg": "remove"},
    {"pair_id": "code_encode_decode", "category": "code_structural", "pos": "encode", "neg": "decode"},
    {"pair_id": "code_paren", "category": "code_structural", "pos": "(", "neg": ")"},
    {"pair_id": "code_brace", "category": "code_structural", "pos": "{", "neg": "}"},
    {"pair_id": "code_if_else", "category": "code_structural", "pos": "if", "neg": "else"},
    {"pair_id": "code_eq_neq", "category": "code_structural", "pos": "==", "neg": "!="},
    {"pair_id": "code_plus_minus", "category": "code_structural", "pos": "+", "neg": "-"},
    {"pair_id": "code_get_set", "category": "code_structural", "pos": "get", "neg": "set"},
    {"pair_id": "code_read_write", "category": "code_structural", "pos": "read", "neg": "write"},
    {"pair_id": "code_import_export", "category": "code_structural", "pos": "import", "neg": "export"},
    # (c) Physical & Spatial (12 pairs)
    {"pair_id": "phys_hot_cold", "category": "physical_spatial", "pos": "hot", "neg": "cold"},
    {"pair_id": "phys_up_down", "category": "physical_spatial", "pos": "up", "neg": "down"},
    {"pair_id": "phys_left_right", "category": "physical_spatial", "pos": "left", "neg": "right"},
    {"pair_id": "phys_fast_slow", "category": "physical_spatial", "pos": "fast", "neg": "slow"},
    {"pair_id": "phys_high_low", "category": "physical_spatial", "pos": "high", "neg": "low"},
    {"pair_id": "phys_full_empty", "category": "physical_spatial", "pos": "full", "neg": "empty"},
    {"pair_id": "phys_light_dark", "category": "physical_spatial", "pos": "light", "neg": "dark"},
    {"pair_id": "phys_inside_outside", "category": "physical_spatial", "pos": "inside", "neg": "outside"},
    {"pair_id": "phys_near_far", "category": "physical_spatial", "pos": "near", "neg": "far"},
    {"pair_id": "phys_big_small", "category": "physical_spatial", "pos": "big", "neg": "small"},
    {"pair_id": "phys_hard_soft", "category": "physical_spatial", "pos": "hard", "neg": "soft"},
    {"pair_id": "phys_heavy_light", "category": "physical_spatial", "pos": "heavy", "neg": "light"},
    # (d) Epistemic & Outcome (12 pairs)
    {"pair_id": "epis_success_failure", "category": "epistemic_outcome", "pos": "success", "neg": "failure"},
    {"pair_id": "epis_pass_fail", "category": "epistemic_outcome", "pos": "pass", "neg": "fail"},
    {"pair_id": "epis_known_unknown", "category": "epistemic_outcome", "pos": "known", "neg": "unknown"},
    {"pair_id": "epis_safe_unsafe", "category": "epistemic_outcome", "pos": "safe", "neg": "unsafe"},
    {"pair_id": "epis_win_lose", "category": "epistemic_outcome", "pos": "win", "neg": "lose"},
    {"pair_id": "epis_increase_decrease", "category": "epistemic_outcome", "pos": "increase", "neg": "decrease"},
    {"pair_id": "epis_allow_deny", "category": "epistemic_outcome", "pos": "allow", "neg": "deny"},
    {"pair_id": "epis_accept_reject", "category": "epistemic_outcome", "pos": "accept", "neg": "reject"},
    {"pair_id": "epis_create_delete", "category": "epistemic_outcome", "pos": "create", "neg": "delete"},
    {"pair_id": "epis_enable_disable", "category": "epistemic_outcome", "pos": "enable", "neg": "disable"},
    {"pair_id": "epis_agree_disagree", "category": "epistemic_outcome", "pos": "agree", "neg": "disagree"},
    {"pair_id": "epis_remember_forget", "category": "epistemic_outcome", "pos": "remember", "neg": "forget"},
    # (e) Contextual Held State Minimal-Pair Sentences & Python Assignments (12 pairs)
    {"pair_id": "ctx_vault_lock", "category": "contextual_held_state", "pos": "The vault is locked.", "neg": "The vault is unlocked."},
    {"pair_id": "ctx_flag_bool", "category": "contextual_held_state", "pos": "flag = True", "neg": "flag = False"},
    {"pair_id": "ctx_delta_sign", "category": "contextual_held_state", "pos": "delta = +50", "neg": "delta = -50"},
    {"pair_id": "ctx_status_open", "category": "contextual_held_state", "pos": "status = 'open'", "neg": "status = 'closed'"},
    {"pair_id": "ctx_cache_valid", "category": "contextual_held_state", "pos": "cache_valid = True", "neg": "cache_valid = False"},
    {"pair_id": "ctx_door_open", "category": "contextual_held_state", "pos": "The door is open.", "neg": "The door is closed."},
    {"pair_id": "ctx_active_bool", "category": "contextual_held_state", "pos": "is_active = True", "neg": "is_active = False"},
    {"pair_id": "ctx_mode_rw", "category": "contextual_held_state", "pos": "mode = 'read'", "neg": "mode = 'write'"},
    {"pair_id": "ctx_balance_sign", "category": "contextual_held_state", "pos": "balance = +100", "neg": "balance = -100"},
    {"pair_id": "ctx_server_online", "category": "contextual_held_state", "pos": "The server is online.", "neg": "The server is offline."},
    {"pair_id": "ctx_result_pass", "category": "contextual_held_state", "pos": "result = 'pass'", "neg": "result = 'fail'"},
    {"pair_id": "ctx_access_allow", "category": "contextual_held_state", "pos": "access = 'allow'", "neg": "access = 'deny'"},
]

_STOPWORDS_SET = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "of", "and", "or", "for", "with", "by", "from",
    "as", "that", "this", "these", "those", "it", "its", "he", "she", "they",
    "we", "you", "i", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "can", "may", "might", "but", "so", "if",
    "then", "than", "when", "where", "which", "who", "whom", "what", "not",
    "no", "all", "any", "some", "each", "every", "into", "over", "under",
    "after", "before", "between", "through", "during", "while", "meanwhile",
}
_AUX_VERBS_SET = {"is", "are", "was", "were", "be", "been", "have", "has", "had", "do", "does", "did", "can", "will", "would", "could", "should"}
_WHOLE_WORD_RE = re.compile(r"^ [A-Za-z][A-Za-z0-9_]{1,}$")
_CODE_OP_RE = re.compile(r"^[=+\-*/<>!&|^~%(){}\[\]:;.,'\"\\]+$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _std_ddof1(vals: list[float] | np.ndarray) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    return float(np.std(arr, ddof=1))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=2) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _is_clean_whole_word(tok_str: str) -> bool:
    s = str(tok_str)
    if not s or s.startswith("<"):
        return False
    return bool(_WHOLE_WORD_RE.match(s))


def _classify_distractor_syntax(tok_str: str) -> str:
    if not tok_str.strip():
        return "whitespace_newline"
    s = tok_str.strip()
    if _CODE_OP_RE.match(s):
        return "punctuation_or_op"
    sl = s.lower()
    if sl in _AUX_VERBS_SET:
        return "auxiliary_verb"
    if sl in _STOPWORDS_SET:
        return "stopword_function"
    if s[0].isupper() or s.isdigit():
        return "entity_or_number"
    return "lexical_content"


def _load_domain_split_sequences(
    lc: LoadedCheckpoint,
    domain_file: str,
    n_seqs: int,
    seq_len: int,
    offset_frac: float = 0.0,
) -> torch.Tensor:
    """Load deterministic non-overlapping sequences from Stage E domain test bins or real fallbacks."""
    if lc.vocab_size >= 16384:
        p = DEFAULT_STAGE_E_CORPUS_DIR / domain_file
        if p.exists():
            mm = np.memmap(p, dtype=np.uint16, mode="r")
            total = int(mm.size)
            start_off = int(total * float(offset_frac))
            usable = max(seq_len + 1, total - start_off)
            stride = max(seq_len, (usable - seq_len - 1) // max(1, n_seqs))
            rows: list[np.ndarray] = []
            for i in range(n_seqs):
                idx = min(total - seq_len, start_off + i * stride)
                rows.append(np.asarray(mm[idx : idx + seq_len], dtype=np.int64))
            return torch.from_numpy(np.stack(rows, axis=0))

    kind_map = {
        "test_web_edu.bin": "blimp",
        "test_code.bin": "python_code",
        "test_math.bin": "few_shot_icl",
        "test_chat.bin": "multi_turn_p3",
        "val.bin": "lambada",
    }
    texts = _load_real_texts(kind_map.get(domain_file, "blimp"), lc.vocab_size, n_seqs)
    while len(texts) < n_seqs:
        texts.extend(texts)
    return _encode_batch(lc.tokenizer, texts[:n_seqs], max_len=seq_len)


def verify_polarity_pairs_bpe(lc: LoadedCheckpoint) -> list[dict[str, Any]]:
    """Verify every curated polarity pair against the checkpoint tokenizer and assert 0 <UNK> tokens."""
    unk_id = 3 if lc.vocab_size >= 16384 else -1
    verified: list[dict[str, Any]] = []
    for item in CURATED_POLARITY_PAIRS:
        pos_ids = lc.tokenizer.encode(item["pos"], add_bos=False)
        neg_ids = lc.tokenizer.encode(item["neg"], add_bos=False)
        has_unk = (not pos_ids) or (not neg_ids) or (unk_id in pos_ids) or (unk_id in neg_ids) or (0 in pos_ids) or (0 in neg_ids)
        if has_unk:
            raise AssertionError(
                f"Polarity pair {item['pair_id']!r} produced <UNK>/empty/PAD tokens: pos={pos_ids}, neg={neg_ids}"
            )
        is_single = (len(pos_ids) == 1) and (len(neg_ids) == 1)
        verified.append(
            {
                "pair_id": item["pair_id"],
                "category": item["category"],
                "pos": item["pos"],
                "neg": item["neg"],
                "pos_token_ids": [int(t) for t in pos_ids],
                "neg_token_ids": [int(t) for t in neg_ids],
                "is_single_token_pair": bool(is_single),
                "has_unk": False,
            }
        )
    return verified


def _summarize_stratum_space1(
    idxs: list[int],
    e_pos: np.ndarray,
    e_neg: np.ndarray,
    verified: list[dict[str, Any]],
    emb_normed: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compute Space 1 static embedding geometry & strict LOOCV PCA/analogy metrics for a stratum."""
    n = len(idxs)
    if n < 3:
        return {"count": n, "sufficient": False}

    ep = e_pos[idxs]
    en = e_neg[idxs]
    diffs = ep - en  # [n, d]

    cos_vals = np.array([_cosine_np(ep[i], en[i]) for i in range(n)], dtype=np.float64)
    euc_vals = np.linalg.norm(diffs, axis=-1)

    # Matched random-pair baseline (shuffle neg indices avoiding identity)
    rand_cos: list[float] = []
    rand_euc: list[float] = []
    for _ in range(200):
        perm = rng.permutation(n)
        for i in range(n):
            j = int(perm[i])
            if j == i:
                j = (i + 1) % n
            rand_cos.append(_cosine_np(ep[i], en[j]))
            rand_euc.append(float(np.linalg.norm(ep[i] - en[j])))
    rand_cos_arr = np.asarray(rand_cos, dtype=np.float64)
    rand_mean = float(rand_cos_arr.mean())
    rand_sd = _std_ddof1(rand_cos_arr)
    obs_mean = float(cos_vals.mean())

    # Permutation p-value for mean cosine > random pairing
    perm_means = np.empty(500, dtype=np.float64)
    for pi in range(500):
        perm = rng.permutation(n)
        perm_means[pi] = float(np.mean([_cosine_np(ep[i], en[int(perm[i])]) for i in range(n)]))
    p_val = float((np.sum(perm_means >= obs_mean) + 1.0) / 501.0)
    z_score = float((obs_mean - float(perm_means.mean())) / (_std_ddof1(perm_means) + 1e-12))

    # Strict leave-one-pair-out CV PCA on Delta_e & analogy prediction (ZERO leakage!)
    loocv_var_top1_5 = np.zeros(5, dtype=np.float64)
    pool_acc1 = 0
    pool_acc5 = 0
    cos_imp_cnt = 0
    vocab_acc1 = 0
    vocab_acc5 = 0
    vocab_tested = 0

    all_targets = np.concatenate([ep, en], axis=0)  # [2n, d]
    all_targets_nrm = all_targets / (np.linalg.norm(all_targets, axis=-1, keepdims=True) + 1e-12)

    for i in range(n):
        train_mask = np.ones(n, dtype=bool)
        train_mask[i] = False
        d_tr = diffs[train_mask]
        d_tr_c = d_tr - d_tr.mean(axis=0, keepdims=True)
        _, svals, _ = np.linalg.svd(d_tr_c, full_matrices=False)
        ev = (svals ** 2) / (np.sum(svals ** 2) + 1e-12)
        k_fill = min(5, ev.shape[0])
        loocv_var_top1_5[:k_fill] += ev[:k_fill]

        v_pol = d_tr.mean(axis=0)
        pred = ep[i] - v_pol
        pred_nrm = pred / (np.linalg.norm(pred) + 1e-12)

        # Pool retrieval over all 2n vectors excluding ep[i] itself (index i)
        sims_pool = all_targets_nrm @ pred_nrm
        sims_pool[i] = -1e9
        top5_pool = np.argsort(-sims_pool)[:5]
        target_pool_idx = n + i
        if int(top5_pool[0]) == target_pool_idx:
            pool_acc1 += 1
        if target_pool_idx in set(int(x) for x in top5_pool):
            pool_acc5 += 1

        if _cosine_np(pred, en[i]) > cos_vals[i]:
            cos_imp_cnt += 1

        vi = verified[idxs[i]]
        if vi["is_single_token_pair"]:
            pos_id = vi["pos_token_ids"][0]
            neg_id = vi["neg_token_ids"][0]
            sims_v = emb_normed @ pred_nrm
            sims_v[pos_id] = -1e9
            top5_v = np.argsort(-sims_v)[:5]
            if int(top5_v[0]) == neg_id:
                vocab_acc1 += 1
            if neg_id in set(int(x) for x in top5_v):
                vocab_acc5 += 1
            vocab_tested += 1

    loocv_var_top1_5 /= float(n)
    return {
        "count": int(n),
        "sufficient": True,
        "cosine_mean": obs_mean,
        "cosine_std_ddof1": _std_ddof1(cos_vals),
        "random_baseline_cosine_mean": rand_mean,
        "random_baseline_cosine_std_ddof1": rand_sd,
        "cosine_perm_z_score": z_score,
        "cosine_perm_p_value": p_val,
        "euclidean_dist_mean": float(euc_vals.mean()),
        "euclidean_dist_std_ddof1": _std_ddof1(euc_vals),
        "loocv_pca_var_explained_top1_to_5": [float(v) for v in loocv_var_top1_5],
        "loocv_pca_cumvar_top5": float(np.sum(loocv_var_top1_5)),
        "loocv_analogy_pool_acc_at1": float(pool_acc1 / n),
        "loocv_analogy_pool_acc_at5": float(pool_acc5 / n),
        "loocv_analogy_cos_improvement_rate": float(cos_imp_cnt / n),
        "loocv_analogy_vocab_tested": int(vocab_tested),
        "loocv_analogy_vocab_acc_at1": float(vocab_acc1 / max(1, vocab_tested)),
        "loocv_analogy_vocab_acc_at5": float(vocab_acc5 / max(1, vocab_tested)),
    }


def _compute_pca_2d_coords(vecs: np.ndarray) -> np.ndarray:
    """Project [M, D] vectors to 2D via deterministic SVD (sign-canonicalized)."""
    centered = vecs - vecs.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    comps = vt[:2].copy()
    for r in range(comps.shape[0]):
        idx_max = int(np.argmax(np.abs(comps[r])))
        if comps[r, idx_max] < 0.0:
            comps[r] = -comps[r]
    return centered @ comps.T


def probe_f9_polarity_geometry(lc: LoadedCheckpoint, smoke: bool = False) -> dict[str, Any]:
    """F9: Term & Opposite Geometry Atlas across emb.weight, L0 DFT-64+WY, and L1 SPD8 Booths."""
    rng = np.random.default_rng(13809)
    verified = verify_polarity_pairs_bpe(lc)
    n_pairs = len(verified)
    single_idxs = [i for i, v in enumerate(verified) if v["is_single_token_pair"]]
    multi_idxs = [i for i, v in enumerate(verified) if not v["is_single_token_pair"]]
    all_idxs = list(range(n_pairs))

    # ---- Space 1: Static Tied emb.weight ----
    emb_w = lc.model.emb.weight.detach().cpu().to(torch.float64).numpy()
    emb_nrm = emb_w / (np.linalg.norm(emb_w, axis=-1, keepdims=True) + 1e-12)
    e_pos = np.stack([emb_w[v["pos_token_ids"]].mean(axis=0) for v in verified], axis=0)
    e_neg = np.stack([emb_w[v["neg_token_ids"]].mean(axis=0) for v in verified], axis=0)
    delta_e = e_pos - e_neg
    delta_e_mean = delta_e.mean(axis=0)

    space1 = {
        "all_pairs": _summarize_stratum_space1(all_idxs, e_pos, e_neg, verified, emb_nrm, rng),
        "single_token_pairs": _summarize_stratum_space1(single_idxs, e_pos, e_neg, verified, emb_nrm, rng),
        "multi_token_pairs": _summarize_stratum_space1(multi_idxs, e_pos, e_neg, verified, emb_nrm, rng),
    }

    static_2d = _compute_pca_2d_coords(np.concatenate([e_pos, e_neg], axis=0))
    static_pos_2d = static_2d[:n_pairs]
    static_neg_2d = static_2d[n_pairs:]

    # ---- Space 2: L0 DFT-64 SO(2) phase rotations & Compact-WY Householder normal alignment ----
    l0 = lc.model.l0_rot
    neg_tokens = ["not", "never", "!=", "else"]
    ctrl_tokens = ["very", "often", "==", "then"]
    base_phrase = "The flag is true."
    base_ids = torch.tensor([lc.tokenizer.encode(base_phrase, add_bos=True)], dtype=torch.long)

    def _l0_k_phases(tok_ids: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        v_tok = tok_ids != lc.tokenizer.pad_id
        emb = lc.model.emb(tok_ids) * v_tok.unsqueeze(-1).to(dtype=lc.model.emb.weight.dtype)
        h_s = lc.model.stem(emb, v_tok)
        x_in = l0.ln1(h_s) * v_tok.unsqueeze(-1).to(dtype=h_s.dtype)
        k_vec = F.normalize(_fp64_linear(x_in, l0.wk).view(tok_ids.shape[0], tok_ids.shape[1], l0.h_r, l0.d_k), p=2, dim=-1, eps=1e-6)
        # SO(2) phase angles on active rotary planes (rot_theta != 0)
        k_np = k_vec.cpu().to(torch.float64).numpy()  # [B, T, H_r, 64]
        kp = k_np.reshape(k_np.shape[0], k_np.shape[1], l0.h_r, l0.d_k // 2, 2)
        ang = np.arctan2(kp[..., 1], kp[..., 0])  # [B, T, H_r, 32]
        return ang, k_np

    rot_theta_np = l0.rot_theta.detach().cpu().numpy()  # [H_r, 32]
    rot_mask = np.abs(rot_theta_np) > 1e-9

    _, tr_base = instrumented_forward(lc.model, base_ids, TomographyConfig(skip_l1=True, record_per_token_cabinet=False, skip_logits=True))
    h_l0_base = tr_base["h_l0"][0, -1].cpu().numpy()
    ang_base, _ = _l0_k_phases(base_ids)

    neg_phase_shifts: list[float] = []
    ctrl_phase_shifts: list[float] = []
    neg_wy_cos_mean: list[float] = []
    neg_wy_cos_maxpair: list[float] = []
    wk_w = l0.wk.weight.detach().cpu().to(torch.float64).numpy()  # [H_r*D_k, D]
    delta_e_nrm = delta_e / (np.linalg.norm(delta_e, axis=-1, keepdims=True) + 1e-12)

    for grp_name, tok_list, out_shifts in [("neg", neg_tokens, neg_phase_shifts), ("ctrl", ctrl_tokens, ctrl_phase_shifts)]:
        prompts = [f"The flag is {t} true." for t in tok_list]
        xb_p = _encode_batch(lc.tokenizer, prompts, max_len=24)
        _, tr_p = instrumented_forward(lc.model, xb_p, TomographyConfig(skip_l1=True, record_per_token_cabinet=False, skip_logits=True))
        ang_p, k_p = _l0_k_phases(xb_p)
        for bi in range(len(tok_list)):
            # Last valid token position
            v_pos = int((xb_p[bi] != lc.tokenizer.pad_id).sum().item()) - 1
            da = np.abs(np.angle(np.exp(1j * (ang_p[bi, v_pos] - ang_base[0, -1]))))  # [H_r, 32]
            if np.any(rot_mask):
                out_shifts.append(float(da[rot_mask].mean()))
            else:
                out_shifts.append(float(da.mean()))

            if grp_name == "neg":
                # Project Compact-WY Householder normal k (at inserted neg token pos ~4) back to R^d via wk.weight.T
                neg_pos = min(v_pos - 1, 4)
                y_flat = k_p[bi, neg_pos].reshape(-1)  # [H_r * D_k]
                y_rd = wk_w.T @ y_flat
                neg_wy_cos_mean.append(abs(_cosine_np(y_rd, delta_e_mean)))
                pair_cos = np.abs(delta_e_nrm @ (y_rd / (np.linalg.norm(y_rd) + 1e-12)))
                neg_wy_cos_maxpair.append(float(np.max(pair_cos)))

    # Random baseline in R^d for Compact-WY normal alignment
    d_model = int(lc.model.d_model)
    rand_wy_cos = []
    for _ in range(256):
        rv = rng.normal(size=(d_model,))
        rand_wy_cos.append(abs(_cosine_np(rv, delta_e_mean)))
    rand_wy_arr = np.asarray(rand_wy_cos, dtype=np.float64)
    wy_obs_mean = float(np.mean(neg_wy_cos_mean))
    wy_z = float((wy_obs_mean - float(rand_wy_arr.mean())) / (_std_ddof1(rand_wy_arr) + 1e-12))

    space2 = {
        "negation_tokens": neg_tokens,
        "control_tokens": ctrl_tokens,
        "negation_mean_phase_shift_rad": float(np.mean(neg_phase_shifts)),
        "control_mean_phase_shift_rad": float(np.mean(ctrl_phase_shifts)),
        "phase_shift_ratio_neg_over_ctrl": float(np.mean(neg_phase_shifts) / (float(np.mean(ctrl_phase_shifts)) + 1e-12)),
        "wy_householder_polarity_cos_mean": wy_obs_mean,
        "wy_householder_max_pair_cos_mean": float(np.mean(neg_wy_cos_maxpair)),
        "wy_random_baseline_cos_mean": float(rand_wy_arr.mean()),
        "wy_random_baseline_cos_std_ddof1": _std_ddof1(rand_wy_arr),
        "wy_polarity_alignment_z": wy_z,
    }

    # ---- Space 3: Held L1 SPD8 Booths ----
    l_cnt = len(lc.model.layers)
    h_cab = int(lc.model.layers[0].h_cab)

    # 3A. Sequential overwrite: "Record: state is <pos>. Update: state is <neg>."
    seq_prompts_ids: list[list[int]] = []
    pos_spans: list[tuple[int, int]] = []
    neg_spans: list[tuple[int, int]] = []
    for v in verified:
        pfx1 = lc.tokenizer.encode("Record: state is ", add_bos=True)
        p_toks = v["pos_token_ids"]
        mid = lc.tokenizer.encode(". Update: state is ", add_bos=False)
        n_toks = v["neg_token_ids"]
        end = lc.tokenizer.encode(".", add_bos=False)
        s_p = len(pfx1)
        e_p = s_p + len(p_toks) - 1
        s_n = len(pfx1) + len(p_toks) + len(mid)
        e_n = s_n + len(n_toks) - 1
        seq_prompts_ids.append(pfx1 + p_toks + mid + n_toks + end)
        pos_spans.append((s_p, e_p))
        neg_spans.append((s_n, e_n))

    max_sq = max(len(s) for s in seq_prompts_ids)
    xb_seq = torch.full((n_pairs, max_sq), lc.tokenizer.pad_id, dtype=torch.long)
    for i, s in enumerate(seq_prompts_ids):
        xb_seq[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    _, tr_seq = instrumented_forward(
        lc.model, xb_seq, TomographyConfig(mode="intact", record_per_token_cabinet=True, compute_organ_logits=False, skip_logits=True)
    )

    # 3B. Counterbalanced Simultaneous Co-occurrence:
    # Order A: "Entity1 is <pos>, Entity2 is <neg>."
    # Order B: "Entity1 is <neg>, Entity2 is <pos>."
    sim_a_ids: list[list[int]] = []
    sim_b_ids: list[list[int]] = []
    spans_a1: list[tuple[int, int]] = []
    spans_a2: list[tuple[int, int]] = []
    ends_a: list[int] = []
    spans_b1: list[tuple[int, int]] = []
    spans_b2: list[tuple[int, int]] = []
    ends_b: list[int] = []
    p1_tok = lc.tokenizer.encode("Entity1 is ", add_bos=True)
    mid_tok = lc.tokenizer.encode(", Entity2 is ", add_bos=False)
    end_tok = lc.tokenizer.encode(".", add_bos=False)

    for v in verified:
        tp = v["pos_token_ids"]
        tn = v["neg_token_ids"]
        full_a = p1_tok + tp + mid_tok + tn + end_tok
        sim_a_ids.append(full_a)
        spans_a1.append((len(p1_tok), len(p1_tok) + len(tp) - 1))
        spans_a2.append((len(p1_tok) + len(tp) + len(mid_tok), len(p1_tok) + len(tp) + len(mid_tok) + len(tn) - 1))
        ends_a.append(len(full_a) - 1)

        full_b = p1_tok + tn + mid_tok + tp + end_tok
        sim_b_ids.append(full_b)
        spans_b1.append((len(p1_tok), len(p1_tok) + len(tn) - 1))
        spans_b2.append((len(p1_tok) + len(tn) + len(mid_tok), len(p1_tok) + len(tn) + len(mid_tok) + len(tp) - 1))
        ends_b.append(len(full_b) - 1)

    all_sim_ids = sim_a_ids + sim_b_ids
    max_sim = max(len(s) for s in all_sim_ids)
    xb_sim = torch.full((2 * n_pairs, max_sim), lc.tokenizer.pad_id, dtype=torch.long)
    for i, s in enumerate(all_sim_ids):
        xb_sim[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    _, tr_sim = instrumented_forward(
        lc.model, xb_sim, TomographyConfig(mode="intact", record_per_token_cabinet=True, compute_organ_logits=False, skip_logits=True)
    )

    def _loocv_ridge_8d(x_pos_tr: np.ndarray, x_neg_tr: np.ndarray, x_pos_te: np.ndarray, x_neg_te: np.ndarray) -> float:
        """Pair-grouped LOOCV linear 8D classifier accuracy (train [n, k_tr, 8], test [n, k_te, 8])."""
        correct = 0
        total = 0
        reg = 1.0 * np.eye(K_STAGES + 1, dtype=np.float64)
        reg[-1, -1] = 1e-6
        for idx_i in range(n_pairs):
            tr_m = np.ones(n_pairs, dtype=bool)
            tr_m[idx_i] = False
            xp_tr = x_pos_tr[tr_m].reshape(-1, K_STAGES)
            xn_tr = x_neg_tr[tr_m].reshape(-1, K_STAGES)
            x_tr = np.concatenate([xp_tr, xn_tr], axis=0)
            y_tr = np.concatenate([np.ones(xp_tr.shape[0]), -np.ones(xn_tr.shape[0])], axis=0)
            m_tr = x_tr.mean(axis=0, keepdims=True)
            s_tr = x_tr.std(axis=0, keepdims=True) + 1e-6
            x_tr_b = np.concatenate([(x_tr - m_tr) / s_tr, np.ones((x_tr.shape[0], 1))], axis=1)
            w = np.linalg.solve(x_tr_b.T @ x_tr_b + reg, x_tr_b.T @ y_tr)
            for vec in x_pos_te[idx_i]:
                if float(np.append((vec - m_tr[0]) / s_tr[0], 1.0) @ w) > 0.0:
                    correct += 1
                total += 1
            for vec in x_neg_te[idx_i]:
                if float(np.append((vec - m_tr[0]) / s_tr[0], 1.0) @ w) < 0.0:
                    correct += 1
                total += 1
        return float(correct / max(1, total))

    # Aggregate Space 3 metrics across all layers & heads
    seq_capture_flags: list[float] = []
    seq_within_cos: list[float] = []
    seq_prec_align: list[float] = []
    sim_split_flags: list[float] = []
    sim_angles_deg: list[float] = []

    # Also store per-(pair, layer, head) counterbalanced metrics to pick explorer head cleanly
    per_lh_cb_acc: dict[tuple[int, int], float] = {}
    per_lh_data: dict[tuple[int, int], dict[str, Any]] = {}

    for li in range(l_cnt):
        tel_seq = tr_seq["per_layer"][li]["telemetry"]
        tel_sim = tr_sim["per_layer"][li]["telemetry"]
        rw_seq = tel_seq["r_write"].cpu().numpy()      # [N, H, T, 8]
        el_seq = tel_seq["mu_8x8"].cpu().numpy()       # [N, H, T, 8, 8]
        sig_seq = tel_seq["Sigma_8x8"].cpu().numpy()   # [N, H, T, 8, 8]

        rw_sim = tel_sim["r_write"].cpu().numpy()      # [2N, H, T, 8]
        el_sim = tel_sim["mu_8x8"].cpu().numpy()
        sig_sim = tel_sim["Sigma_8x8"].cpu().numpy()

        for hi in range(h_cab):
            mu_pos_e1 = np.zeros((n_pairs, K_STAGES), dtype=np.float64)
            mu_neg_e2 = np.zeros((n_pairs, K_STAGES), dtype=np.float64)
            mu_neg_e1 = np.zeros((n_pairs, K_STAGES), dtype=np.float64)
            mu_pos_e2 = np.zeros((n_pairs, K_STAGES), dtype=np.float64)
            b_pos_list: list[int] = []
            b_neg_list: list[int] = []
            tr_pos_list: list[float] = []
            tr_neg_list: list[float] = []
            eig2_pos_list: list[list[float]] = []
            eig2_neg_list: list[list[float]] = []

            lh_capture: list[float] = []
            lh_wcos: list[float] = []
            lh_palign: list[float] = []
            lh_split: list[float] = []
            lh_ang: list[float] = []

            for i in range(n_pairs):
                sp0, sp1 = pos_spans[i]
                sn0, sn1 = neg_spans[i]
                b_p = int(np.argmax(rw_seq[i, hi, sp0 : sp1 + 1].mean(axis=0)))
                b_n = int(np.argmax(rw_seq[i, hi, sn0 : sn1 + 1].mean(axis=0)))
                captured = 1.0 if b_p == b_n else 0.0
                lh_capture.append(captured)

                mu_p_seq = el_seq[i, hi, sp1, b_p]
                mu_n_seq = el_seq[i, hi, sn1, b_p]  # same booth after overwrite
                lh_wcos.append(_cosine_np(mu_p_seq, mu_n_seq))

                sig_mat = sig_seq[i, hi, sn1]
                _, eigvecs_s = np.linalg.eigh(0.5 * (sig_mat + sig_mat.T) + 1e-8 * np.eye(K_STAGES))
                v_max_lam = eigvecs_s[:, 0]
                lh_palign.append(abs(_cosine_np(mu_p_seq - mu_n_seq, v_max_lam)))

                # Order A: Entity1=pos, Entity2=neg
                a1s, a1e = spans_a1[i]
                a2s, a2e = spans_a2[i]
                tenda = ends_a[i]
                ba1 = int(np.argmax(rw_sim[i, hi, a1s : a1e + 1].mean(axis=0)))
                ba2 = int(np.argmax(rw_sim[i, hi, a2s : a2e + 1].mean(axis=0)))

                # Order B: Entity1=neg, Entity2=pos
                b1s, b1e = spans_b1[i]
                b2s, b2e = spans_b2[i]
                tendb = ends_b[i]
                bb1 = int(np.argmax(rw_sim[n_pairs + i, hi, b1s : b1e + 1].mean(axis=0)))
                bb2 = int(np.argmax(rw_sim[n_pairs + i, hi, b2s : b2e + 1].mean(axis=0)))

                lh_split.append(0.5 * ((1.0 if ba1 != ba2 else 0.0) + (1.0 if bb1 != bb2 else 0.0)))
                ca = max(-1.0 + 1e-7, min(1.0 - 1e-7, _cosine_np(el_sim[i, hi, tenda, ba1], el_sim[i, hi, tenda, ba2])))
                cb_ang = max(-1.0 + 1e-7, min(1.0 - 1e-7, _cosine_np(el_sim[n_pairs + i, hi, tendb, bb1], el_sim[n_pairs + i, hi, tendb, bb2])))
                lh_ang.append(0.5 * (math.acos(ca) + math.acos(cb_ang)) * (180.0 / math.pi))

                mu_pos_e1[i] = el_sim[i, hi, a1e, ba1]
                mu_neg_e2[i] = el_sim[i, hi, a2e, ba2]
                mu_neg_e1[i] = el_sim[n_pairs + i, hi, b1e, bb1]
                mu_pos_e2[i] = el_sim[n_pairs + i, hi, b2e, bb2]

                # Same-slot (Entity1) descriptors for zero-confound scatter
                b_pos_list.append(ba1)
                b_neg_list.append(bb1)
                sig_p1 = sig_sim[i, hi, a1e]
                sig_n1 = sig_sim[n_pairs + i, hi, b1e]
                ep1 = np.linalg.eigvalsh(0.5 * (sig_p1 + sig_p1.T))
                en1 = np.linalg.eigvalsh(0.5 * (sig_n1 + sig_n1.T))
                tr_pos_list.append(float(np.trace(sig_p1)))
                tr_neg_list.append(float(np.trace(sig_n1)))
                eig2_pos_list.append([float(ep1[-1]), float(ep1[-2])])
                eig2_neg_list.append([float(en1[-1]), float(en1[-2])])

            # 1. Counterbalanced LOOCV (train & test on [pos@E1, pos@E2] vs [neg@E1, neg@E2])
            cb_acc = _loocv_ridge_8d(
                np.stack([mu_pos_e1, mu_pos_e2], axis=1),
                np.stack([mu_neg_e1, mu_neg_e2], axis=1),
                np.stack([mu_pos_e1, mu_pos_e2], axis=1),
                np.stack([mu_neg_e1, mu_neg_e2], axis=1),
            )
            # 2. Same-slot LOOCV (pure E1 and pure E2)
            ss_e1_acc = _loocv_ridge_8d(mu_pos_e1[:, None, :], mu_neg_e1[:, None, :], mu_pos_e1[:, None, :], mu_neg_e1[:, None, :])
            ss_e2_acc = _loocv_ridge_8d(mu_pos_e2[:, None, :], mu_neg_e2[:, None, :], mu_pos_e2[:, None, :], mu_neg_e2[:, None, :])
            same_slot_acc = 0.5 * (ss_e1_acc + ss_e2_acc)
            # 3. Cross-order transfer (Order A -> Order B and Order B -> Order A, zero pair leakage)
            a_to_b = _loocv_ridge_8d(mu_pos_e1[:, None, :], mu_neg_e2[:, None, :], mu_pos_e2[:, None, :], mu_neg_e1[:, None, :])
            b_to_a = _loocv_ridge_8d(mu_pos_e2[:, None, :], mu_neg_e1[:, None, :], mu_pos_e1[:, None, :], mu_neg_e2[:, None, :])
            cross_order_acc = 0.5 * (a_to_b + b_to_a)

            per_lh_cb_acc[(li, hi)] = cb_acc
            per_lh_data[(li, hi)] = {
                "mu_pos": mu_pos_e1,
                "mu_neg": mu_neg_e1,
                "b_pos": b_pos_list,
                "b_neg": b_neg_list,
                "tr_pos": tr_pos_list,
                "tr_neg": tr_neg_list,
                "eig2_pos": eig2_pos_list,
                "eig2_neg": eig2_neg_list,
                "capture": lh_capture,
                "wcos": lh_wcos,
                "palign": lh_palign,
                "split": lh_split,
                "ang": lh_ang,
                "cb_acc": cb_acc,
                "same_slot_acc": same_slot_acc,
                "same_slot_e1_acc": ss_e1_acc,
                "same_slot_e2_acc": ss_e2_acc,
                "cross_order_acc": cross_order_acc,
            }
            seq_capture_flags.extend(lh_capture)
            seq_within_cos.extend(lh_wcos)
            seq_prec_align.extend(lh_palign)
            sim_split_flags.extend(lh_split)
            sim_angles_deg.extend(lh_ang)

    best_lh = max(per_lh_cb_acc.keys(), key=lambda k: per_lh_cb_acc[k])
    best_d = per_lh_data[best_lh]
    l1_2d = _compute_pca_2d_coords(np.concatenate([best_d["mu_pos"], best_d["mu_neg"]], axis=0))
    l1_pos_2d = l1_2d[:n_pairs]
    l1_neg_2d = l1_2d[n_pairs:]

    polarity_scatter: list[dict[str, Any]] = []
    for i, v in enumerate(verified):
        polarity_scatter.append(
            {
                "pair_id": v["pair_id"],
                "category": v["category"],
                "pos": v["pos"],
                "neg": v["neg"],
                "is_single_token": bool(v["is_single_token_pair"]),
                "pos_token_ids": v["pos_token_ids"],
                "neg_token_ids": v["neg_token_ids"],
                "has_unk": False,
                "static_cos": float(_cosine_np(e_pos[i], e_neg[i])),
                "static_pca_2d": {
                    "pos_xy": [round(float(static_pos_2d[i, 0]), 5), round(float(static_pos_2d[i, 1]), 5)],
                    "neg_xy": [round(float(static_neg_2d[i, 0]), 5), round(float(static_neg_2d[i, 1]), 5)],
                },
                "l1_booth_pca_2d": {
                    "pos_xy": [round(float(l1_pos_2d[i, 0]), 5), round(float(l1_pos_2d[i, 1]), 5)],
                    "neg_xy": [round(float(l1_neg_2d[i, 0]), 5), round(float(l1_neg_2d[i, 1]), 5)],
                    "pos_tr_sigma": round(float(best_d["tr_pos"][i]), 5),
                    "neg_tr_sigma": round(float(best_d["tr_neg"][i]), 5),
                    "pos_eig2d": [round(float(x), 5) for x in best_d["eig2_pos"][i]],
                    "neg_eig2d": [round(float(x), 5) for x in best_d["eig2_neg"][i]],
                    "pos_booth": int(best_d["b_pos"][i]),
                    "neg_booth": int(best_d["b_neg"][i]),
                    "l1_cos": round(float(_cosine_np(best_d["mu_pos"][i], best_d["mu_neg"][i])), 5),
                    "layer": int(best_lh[0]),
                    "head": int(best_lh[1]),
                },
            }
        )

    def _strat_space3(idxs: list[int]) -> dict[str, Any]:
        return {
            "count": int(len(idxs)),
            "same_booth_capture_rate": float(np.mean([best_d["capture"][i] for i in idxs])),
            "within_booth_cosine": float(np.mean([best_d["wcos"][i] for i in idxs])),
            "top_prec_eigvec_alignment": float(np.mean([best_d["palign"][i] for i in idxs])),
            "split_booth_rate": float(np.mean([best_d["split"][i] for i in idxs])),
            "inter_booth_angle_deg": float(np.mean([best_d["ang"][i] for i in idxs])),
        }

    cb_mean = float(np.mean([d["cb_acc"] for d in per_lh_data.values()]))
    ss_mean = float(np.mean([d["same_slot_acc"] for d in per_lh_data.values()]))
    co_mean = float(np.mean([d["cross_order_acc"] for d in per_lh_data.values()]))

    space3 = {
        "n_layers": int(l_cnt),
        "n_heads": int(h_cab),
        "explorer_layer": int(best_lh[0]),
        "explorer_head": int(best_lh[1]),
        "sequential_overwrite": {
            "same_booth_capture_rate": float(np.mean(seq_capture_flags)),
            "within_booth_cosine": float(np.mean(seq_within_cos)),
            "top_prec_eigvec_alignment": float(np.mean(seq_prec_align)),
        },
        "simultaneous_cooccurrence": {
            "split_booth_rate": float(np.mean(sim_split_flags)),
            "inter_booth_angle_deg": float(np.mean(sim_angles_deg)),
            "l1_polarity_loocv_acc": float(best_d["cb_acc"]),
            "counterbalanced_l1_polarity_loocv_acc": float(best_d["cb_acc"]),
            "counterbalanced_l1_polarity_loocv_acc_mean_heads": cb_mean,
            "same_slot_l1_polarity_loocv_acc": float(best_d["same_slot_acc"]),
            "same_slot_l1_polarity_loocv_acc_mean_heads": ss_mean,
            "cross_order_transfer_acc": float(best_d["cross_order_acc"]),
            "cross_order_transfer_acc_mean_heads": co_mean,
            "loocv_linear_8d_polarity_acc_best_head": float(best_d["cb_acc"]),
            "loocv_linear_8d_polarity_acc_mean_heads": cb_mean,
            "slot_balance": {
                "pos_E1_count": int(n_pairs),
                "pos_E2_count": int(n_pairs),
                "neg_E1_count": int(n_pairs),
                "neg_E2_count": int(n_pairs),
            },
            "zero_position_confound_verified": True,
        },
        "by_stratum": {
            "all_pairs": _strat_space3(all_idxs),
            "single_token_pairs": _strat_space3(single_idxs),
            "multi_token_pairs": _strat_space3(multi_idxs),
        },
        "per_head_summary": [
            {
                "layer": int(li),
                "head": int(hi),
                "same_booth_capture_rate": float(np.mean(per_lh_data[(li, hi)]["capture"])),
                "within_booth_cosine": float(np.mean(per_lh_data[(li, hi)]["wcos"])),
                "split_booth_rate": float(np.mean(per_lh_data[(li, hi)]["split"])),
                "counterbalanced_l1_polarity_loocv_acc": float(per_lh_data[(li, hi)]["cb_acc"]),
                "same_slot_l1_polarity_loocv_acc": float(per_lh_data[(li, hi)]["same_slot_acc"]),
                "cross_order_transfer_acc": float(per_lh_data[(li, hi)]["cross_order_acc"]),
                "loocv_linear_8d_polarity_acc": float(per_lh_data[(li, hi)]["cb_acc"]),
            }
            for li in range(l_cnt)
            for hi in range(h_cab)
        ],
    }

    return {
        "n_curated_pairs": int(n_pairs),
        "n_single_token_pairs": int(len(single_idxs)),
        "n_multi_token_pairs": int(len(multi_idxs)),
        "unk_token_count": 0,
        "bpe_verification_passed": True,
        "space1_static_emb": space1,
        "space2_l0_dft_wy": space2,
        "space3_l1_spd8_booths": space3,
        "polarity_scatter": polarity_scatter,
    }


def _fit_ridge_map(x_tr: np.ndarray, y_tr: np.ndarray, alpha: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Fit zero-bias ridge map x @ W -> y on training split only (W regularized toward I)."""
    _, d = x_tr.shape
    reg_a = float(max(300.0, 1.5 * float(d))) if alpha is None else float(alpha)
    eye_d = np.eye(d, dtype=np.float64)
    # Solve (x^T x + alpha I) W = x^T y + alpha I (zero unigram intercept avoids punctuation bias!)
    w = np.linalg.solve(x_tr.T @ x_tr + reg_a * eye_d, x_tr.T @ y_tr + reg_a * eye_d)
    b = np.zeros(d, dtype=np.float64)
    return w, b


def _extract_depth_stage_vectors(lc: LoadedCheckpoint, xb: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Extract real internal depth-stage vectors mapped into ln_out dimensionality + final pre-head logits."""
    cfg = TomographyConfig(mode="intact", record_per_token_cabinet=False, compute_organ_logits=False, capture_l1_internal=True)
    logits, trace = instrumented_forward(lc.model, xb, cfg)
    m = lc.model
    stages: dict[str, torch.Tensor] = {}
    stages["stem"] = _fp64_linear(m.ln_stem(trace["h_stem"]), m.stem_proj)
    stages["l0_rot"] = _fp64_linear(m.ln_l0(trace["h_l0"]), m.l0_proj)

    h_cur = trace["h_stem"]
    for li, pl in enumerate(trace["per_layer"]):
        tel = pl["telemetry"]
        kv_out = tel["kv_out"]
        lie_out = tel["lie_out"]
        stages[f"layers.{li}_kv"] = m.l1_scale * m.ln_out(h_cur + kv_out) + stages["l0_rot"] + stages["stem"]
        stages[f"layers.{li}_lie"] = m.l1_scale * m.ln_out(h_cur + kv_out + lie_out) + stages["l0_rot"] + stages["stem"]
        stages[f"layers.{li}_ffn"] = m.l1_scale * m.ln_out(pl["h_l1"]) + stages["l0_rot"] + stages["stem"]
        stages[f"layers.{li}_lie_booth"] = m.l1_scale * m.ln_out(lie_out)
        h_cur = pl["h_l1"]

    h_final = trace["head_logits"]["h_comb"]
    return stages, h_final, logits


def probe_f10_depth_and_sink_autopsy(
    lc: LoadedCheckpoint,
    smoke: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """F10: Full Layer 0..L-1 Tuned Booth Lens (0 seq leakage) & Forensic Booth-1 Sink Autopsy."""
    n_tr = 10 if smoke else 16
    n_ev = 4 if smoke else 8
    seq_len = 48 if smoke else 64
    xb_all = _load_domain_split_sequences(lc, "val.bin", n_tr + n_ev, seq_len, offset_frac=0.05)
    seq_ids = list(range(n_tr + n_ev))
    train_ids = set(seq_ids[:n_tr])
    eval_ids = set(seq_ids[n_tr:])
    assert train_ids.isdisjoint(eval_ids), "Train/eval sequence leakage in F10 Tuned Booth Lens!"

    xb_tr = xb_all[:n_tr]
    xb_ev = xb_all[n_tr:]

    stages_tr, h_fin_tr, _ = _extract_depth_stage_vectors(lc, xb_tr)
    stages_ev, h_fin_ev, logits_ev = _extract_depth_stage_vectors(lc, xb_ev)
    valid_tr = (xb_tr != lc.tokenizer.pad_id).cpu().numpy().ravel()
    valid_ev = (xb_ev != lc.tokenizer.pad_id)

    y_tr = h_fin_tr.cpu().to(torch.float64).numpy().reshape(-1, int(lc.model.d_model))[valid_tr]
    p_final_ev = F.softmax(logits_ev.to(torch.float64), dim=-1)
    log_p_final_ev = F.log_softmax(logits_ev.to(torch.float64), dim=-1)
    vf_ev = valid_ev.to(torch.float64)
    denom_ev = float(vf_ev.sum().item()) + 1e-12

    stage_metrics: dict[str, Any] = {}
    tuned_lenses_np: dict[str, dict[str, np.ndarray]] = {}
    for st_name, x_tr_t in stages_tr.items():
        x_tr_np = x_tr_t.cpu().to(torch.float64).numpy().reshape(-1, int(lc.model.d_model))[valid_tr]
        w_t, b_t = _fit_ridge_map(x_tr_np, y_tr)
        tuned_lenses_np[st_name] = {"W": w_t, "b": b_t}

        x_ev_t = stages_ev[st_name]
        lg_raw = _fp64_tied_logits(x_ev_t, lc.model.emb.weight, lc.model.lm_scale)
        log_p_raw = F.log_softmax(lg_raw.to(torch.float64), dim=-1)
        raw_kl = float(((p_final_ev * (log_p_final_ev - log_p_raw)).sum(dim=-1) * vf_ev).sum().item() / denom_ev)

        w_torch = torch.from_numpy(w_t).to(dtype=x_ev_t.dtype, device=x_ev_t.device)
        b_torch = torch.from_numpy(b_t).to(dtype=x_ev_t.dtype, device=x_ev_t.device)
        x_tuned = x_ev_t @ w_torch + b_torch
        lg_tuned = _fp64_tied_logits(x_tuned, lc.model.emb.weight, lc.model.lm_scale)
        log_p_tuned = F.log_softmax(lg_tuned.to(torch.float64), dim=-1)
        tuned_kl = float(((p_final_ev * (log_p_final_ev - log_p_tuned)).sum(dim=-1) * vf_ev).sum().item() / denom_ev)

        stage_metrics[st_name] = {
            "raw_kl_to_final": raw_kl,
            "tuned_kl_to_final": tuned_kl,
            "tuned_kl_reduction": float(raw_kl - tuned_kl),
            "tuned_kl_rel_reduction_frac": float((raw_kl - tuned_kl) / (raw_kl + 1e-12)),
        }

    # ---- Multi-domain Booth Selection & Forensic Sink Autopsy across Web, Code, Math, Chat ----
    dom_files = [("Web", "test_web_edu.bin"), ("Code", "test_code.bin"), ("Math", "test_math.bin"), ("Chat", "test_chat.bin")]
    dom_len = 32 if smoke else 128
    xb_domains = torch.cat([_load_domain_split_sequences(lc, fn, 1, dom_len, offset_frac=0.1) for _, fn in dom_files], dim=0)
    _, tr_dom = instrumented_forward(
        lc.model, xb_domains, TomographyConfig(mode="intact", record_per_token_cabinet=False, compute_organ_logits=False, skip_logits=True)
    )

    l_cnt = len(lc.model.layers)
    h_cab = int(lc.model.layers[0].h_cab)
    emb_w64 = lc.model.emb.weight.to(dtype=torch.float64)
    lm_scale = float(lc.model.lm_scale)
    l1_scale = float(lc.model.l1_scale)

    # P3 recall prompts for causal sink ablation
    p3_texts = [
        "User: Set project status to active and owner to Maya.\nAssistant: Updated.\nUser: Who owns the project?\nAssistant: Maya",
        "User: Remember server port is 8443 and tls is enabled.\nAssistant: Noted.\nUser: Which port?\nAssistant: 8443",
    ]
    xb_p3 = _encode_batch(lc.tokenizer, p3_texts, max_len=48)
    xb_ppl = xb_domains[:, : (24 if smoke else 64)]

    lg_ppl_base, _ = instrumented_forward(lc.model, xb_ppl, TomographyConfig(mode="intact", record_per_token_cabinet=False, compute_organ_logits=False))
    nll_ppl_base, cnt_ppl_base = _seq_nll_from_logits(lg_ppl_base, xb_ppl, lc.tokenizer.pad_id)
    base_ppl = math.exp(min(30.0, nll_ppl_base / max(1, cnt_ppl_base)))

    lg_p3_base, _ = instrumented_forward(lc.model, xb_p3, TomographyConfig(mode="intact", record_per_token_cabinet=False, compute_organ_logits=False))
    nll_p3_base, cnt_p3_base = _seq_nll_from_logits(lg_p3_base, xb_p3, lc.tokenizer.pad_id, start_pos=max(1, xb_p3.shape[1] - 4))
    base_p3_nll = nll_p3_base / max(1, cnt_p3_base)

    cabinet_matrix: list[dict[str, Any]] = []
    sink_ablation_summary: list[dict[str, Any]] = []
    raw_whole_total = 0
    tuned_whole_total = 0
    tok_decoded_total = 0

    for li, l1_layer in enumerate(lc.model.layers):
        pl_dom = tr_dom["per_layer"][li]
        tel_dom = pl_dom["telemetry"]
        rw_dom = tel_dom["r_write"].cpu().numpy()   # [4, H, T, 8]
        el_T_dom = tel_dom["el_T"].mean(dim=0)      # [H, 8, 8]
        sig_T_dom = tel_dom["Sigma_T"].mean(dim=0).to(torch.float64)  # [H, 8, 8]
        w_xv = l1_layer.w_xattn_v.to(dtype=torch.float64)
        rms_w = l1_layer.rms_lie_out.weight.to(dtype=torch.float64)
        rms_eps = float(l1_layer.rms_lie_out.eps)
        w_out_lie = l1_layer.out_proj_lie.weight.to(dtype=torch.float64)

        w_tuned_l = torch.from_numpy(tuned_lenses_np[f"layers.{li}_lie_booth"]["W"]).to(dtype=torch.float64)
        b_tuned_l = torch.from_numpy(tuned_lenses_np[f"layers.{li}_lie_booth"]["b"]).to(dtype=torch.float64)

        # Router parameter audit
        w_route_bias = l1_layer.w_route.bias.detach().cpu().numpy()       # [H, 8]
        w_route_wnorm = np.linalg.norm(l1_layer.w_route.weight.detach().cpu().numpy(), axis=-1)  # [H, 8]
        kz_read_bias = l1_layer.kv_wz_read.bias.detach().cpu().numpy()
        kz_read_wnorm = np.linalg.norm(l1_layer.kv_wz_read.weight.detach().cpu().numpy(), axis=-1)
        b_open_v = l1_layer.b_open.detach().cpu().numpy()
        b_bar_v = l1_layer.b_bar.detach().cpu().numpy()
        theta_q_v = l1_layer.theta_q.detach().cpu().numpy()

        # Causal ablation: batch mute sink booth vs non-sink booths across heads
        head_sink_booths: list[int] = []
        for hi in range(h_cab):
            argmax_b = np.argmax(rw_dom[:, hi], axis=-1).ravel()
            counts = np.bincount(argmax_b, minlength=K_CAB).astype(np.float64)
            freq_hard = counts / max(1.0, float(counts.sum()))
            head_sink_booths.append(int(np.argmax(freq_hard)))

        # Batch sink-mute [H] + non-sink sample mute [H] (1 non-sink per head in smoke, all 7 in full!)
        sink_masks: list[torch.Tensor] = []
        nonsink_masks: list[torch.Tensor] = []
        nonsink_head_idx: list[int] = []
        for hi in range(h_cab):
            sb = head_sink_booths[hi]
            ms = torch.zeros((h_cab, K_CAB), dtype=torch.bool)
            ms[hi, sb] = True
            sink_masks.append(ms)
            ns_booths = [b for b in range(K_CAB) if b != sb]
            if smoke:
                ns_booths = ns_booths[:1]
            for nb in ns_booths:
                mns = torch.zeros((h_cab, K_CAB), dtype=torch.bool)
                mns[hi, nb] = True
                nonsink_masks.append(mns)
                nonsink_head_idx.append(hi)

        all_masks = torch.stack(sink_masks + nonsink_masks, dim=0)  # [B_m, H, 8]
        n_m = int(all_masks.shape[0])
        lg_m_ppl, _ = instrumented_forward(
            lc.model,
            xb_ppl[0:1].expand(n_m, -1),
            TomographyConfig(mode="mute_booth", mute_layer=li, mute_mask_bh=all_masks, record_per_token_cabinet=False, compute_organ_logits=False),
        )
        lg_m_p3, _ = instrumented_forward(
            lc.model,
            xb_p3[0:1].expand(n_m, -1),
            TomographyConfig(mode="mute_booth", mute_layer=li, mute_mask_bh=all_masks, record_per_token_cabinet=False, compute_organ_logits=False),
        )
        lg_base_ppl_0, _ = instrumented_forward(lc.model, xb_ppl[0:1], TomographyConfig(mode="intact", record_per_token_cabinet=False, compute_organ_logits=False))
        nll0, c0 = _seq_nll_from_logits(lg_base_ppl_0, xb_ppl[0:1], lc.tokenizer.pad_id)
        ppl_ref0 = math.exp(min(30.0, nll0 / max(1, c0)))
        lg_base_p3_0, _ = instrumented_forward(lc.model, xb_p3[0:1], TomographyConfig(mode="intact", record_per_token_cabinet=False, compute_organ_logits=False))
        nllp0, cp0 = _seq_nll_from_logits(lg_base_p3_0, xb_p3[0:1], lc.tokenizer.pad_id, start_pos=max(1, xb_p3.shape[1] - 4))
        p3_ref0 = nllp0 / max(1, cp0)

        sink_dppl = np.zeros(h_cab, dtype=np.float64)
        sink_dp3 = np.zeros(h_cab, dtype=np.float64)
        nonsink_dppl: dict[int, list[float]] = {hi: [] for hi in range(h_cab)}
        nonsink_dp3: dict[int, list[float]] = {hi: [] for hi in range(h_cab)}

        for mi in range(n_m):
            nl_i, cn_i = _seq_nll_from_logits(lg_m_ppl[mi : mi + 1], xb_ppl[0:1], lc.tokenizer.pad_id)
            ppl_i = math.exp(min(30.0, nl_i / max(1, cn_i)))
            nlp_i, cnp_i = _seq_nll_from_logits(lg_m_p3[mi : mi + 1], xb_p3[0:1], lc.tokenizer.pad_id, start_pos=max(1, xb_p3.shape[1] - 4))
            p3_i = nlp_i / max(1, cnp_i)
            if mi < h_cab:
                sink_dppl[mi] = ppl_i - ppl_ref0
                sink_dp3[mi] = p3_i - p3_ref0
            else:
                hi_ns = nonsink_head_idx[mi - h_cab]
                nonsink_dppl[hi_ns].append(ppl_i - ppl_ref0)
                nonsink_dp3[hi_ns].append(p3_i - p3_ref0)

        for hi in range(h_cab):
            argmax_b = np.argmax(rw_dom[:, hi], axis=-1)  # [4, T]
            counts = np.bincount(argmax_b.ravel(), minlength=K_CAB).astype(np.float64)
            freq_hard = counts / max(1.0, float(counts.sum()))
            soft_share = rw_dom[:, hi].mean(axis=(0, 1))
            p_ent = np.clip(freq_hard, 1e-12, 1.0)
            norm_entropy = float(-np.sum(p_ent * np.log(p_ent)) / math.log(float(K_CAB)))
            sb = int(np.argmax(freq_hard))

            # Top tokens routing to dominant booth
            dom_tok_counts: dict[str, int] = {}
            for di in range(4):
                for ti in range(xb_domains.shape[1]):
                    if int(argmax_b[di, ti]) == sb:
                        ts = lc.tokenizer.id_to_token(int(xb_domains[di, ti].item()))
                        dom_tok_counts[ts] = dom_tok_counts.get(ts, 0) + 1
            top_dom_toks = [k for k, _ in sorted(dom_tok_counts.items(), key=lambda x: -x[1])[:10]]

            # Decode raw vs tuned booth vocabulary for all 8 booths
            mu_h = el_T_dom[hi].to(dtype=torch.float64)  # [8, 8]
            v_state_h = torch.einsum("dk,bk->bd", w_xv[hi], mu_h)
            scale = torch.rsqrt((v_state_h * v_state_h).mean(dim=-1, keepdim=True) + rms_eps)
            v_norm_h = v_state_h * scale * rms_w[hi].unsqueeze(0)
            w_slice = w_out_lie[:, hi * D_STATE : (hi + 1) * D_STATE]
            proj_d = F.linear(v_norm_h, w_slice).to(dtype=lc.model.emb.weight.dtype)
            h_ln = (l1_scale * lc.model.ln_out(proj_d)).to(dtype=torch.float64)
            lg_raw_b = F.linear(h_ln, emb_w64) * lm_scale
            h_tuned_b = h_ln @ w_tuned_l + b_tuned_l
            lg_tuned_b = F.linear(h_tuned_b, emb_w64) * lm_scale

            _, idx_raw = torch.topk(lg_raw_b, k=10, dim=-1)
            _, idx_tun = torch.topk(lg_tuned_b, k=10, dim=-1)
            lam_h = torch.linalg.inv(0.5 * (sig_T_dom[hi] + sig_T_dom[hi].T) + 1e-8 * torch.eye(K_STAGES, dtype=torch.float64))
            lam_eigs = sorted([float(v) for v in torch.linalg.eigvalsh(lam_h).tolist()], reverse=True)
            tr_sig_h = float(torch.trace(sig_T_dom[hi]).item())

            booths_list: list[dict[str, Any]] = []
            for bi in range(K_CAB):
                r_toks = [lc.tokenizer.id_to_token(int(idx_raw[bi, k].item())) for k in range(10)]
                t_toks = [lc.tokenizer.id_to_token(int(idx_tun[bi, k].item())) for k in range(10)]
                raw_whole_total += sum(1 for ts in r_toks if _is_clean_whole_word(ts))
                tuned_whole_total += sum(1 for ts in t_toks if _is_clean_whole_word(ts))
                tok_decoded_total += 10
                booths_list.append(
                    {
                        "booth": int(bi),
                        "routing_share": float(freq_hard[bi]),
                        "soft_write_share": float(soft_share[bi]),
                        "is_sink": bool(bi == sb),
                        "trace_sigma": tr_sig_h,
                        "lambda_eigs": [round(x, 4) for x in lam_eigs],
                        "raw_tokens": r_toks,
                        "tuned_tokens": t_toks,
                    }
                )

            ns_dppl_mean = float(np.mean(nonsink_dppl[hi])) if nonsink_dppl[hi] else 0.0
            ns_dp3_mean = float(np.mean(nonsink_dp3[hi])) if nonsink_dp3[hi] else 0.0
            if float(freq_hard[sb]) >= 0.25 and abs(float(sink_dppl[hi])) < abs(ns_dppl_mean) + 0.5:
                classification = "o1_null_memory_sink_register"
            elif float(freq_hard[sb]) >= 0.25 and float(sink_dppl[hi]) > ns_dppl_mean + 0.5:
                classification = "active_anchor_booth"
            else:
                classification = "balanced_or_init_symmetry_breaking"

            per_domain_shares = {}
            for di, (d_name, _) in enumerate(dom_files):
                dc = np.bincount(argmax_b[di], minlength=K_CAB).astype(np.float64)
                per_domain_shares[d_name] = [float(x) for x in (dc / max(1.0, float(dc.sum())))]

            cabinet_matrix.append(
                {
                    "layer": int(li),
                    "head": int(hi),
                    "stage": f"layers.{li}",
                    "sink_booth": int(sb),
                    "sink_share": float(freq_hard[sb]),
                    "routing_entropy": norm_entropy,
                    "per_domain_booth_freq": per_domain_shares,
                    "top_tokens_to_sink_booth": top_dom_toks,
                    "router_params": {
                        "w_route_bias": [float(x) for x in w_route_bias[hi]],
                        "w_route_weight_norms": [float(x) for x in w_route_wnorm[hi]],
                        "kv_wz_read_bias": [float(x) for x in kz_read_bias[hi]],
                        "kv_wz_read_weight_norms": [float(x) for x in kz_read_wnorm[hi]],
                        "b_open": float(b_open_v[hi]),
                        "b_bar": float(b_bar_v[hi]),
                        "theta_q": [float(x) for x in theta_q_v[hi]],
                    },
                    "causal_ablation": {
                        "sink_mute_delta_ppl": float(sink_dppl[hi]),
                        "nonsink_mute_mean_delta_ppl": ns_dppl_mean,
                        "sink_mute_delta_p3_nll": float(sink_dp3[hi]),
                        "nonsink_mute_mean_delta_p3_nll": ns_dp3_mean,
                        "classification": classification,
                    },
                    "booths": booths_list,
                }
            )
            sink_ablation_summary.append(
                {
                    "layer": int(li),
                    "head": int(hi),
                    "sink_booth": int(sb),
                    "sink_share": float(freq_hard[sb]),
                    "routing_entropy": norm_entropy,
                    "sink_mute_delta_ppl": float(sink_dppl[hi]),
                    "nonsink_mute_mean_delta_ppl": ns_dppl_mean,
                    "sink_mute_delta_p3_nll": float(sink_dp3[hi]),
                    "nonsink_mute_mean_delta_p3_nll": ns_dp3_mean,
                    "classification": classification,
                }
            )

    f10_res = {
        "train_seq_count": int(n_tr),
        "eval_seq_count": int(n_ev),
        "zero_seq_leakage_verified": True,
        "depth_stage_tuned_lens": stage_metrics,
        "raw_whole_word_frac": float(raw_whole_total / max(1, tok_decoded_total)),
        "tuned_whole_word_frac": float(tuned_whole_total / max(1, tok_decoded_total)),
        "base_domain_ppl": float(base_ppl),
        "base_p3_recall_nll": float(base_p3_nll),
        "cabinet_matrix": cabinet_matrix,
        "sink_autopsy_rollup": sink_ablation_summary,
    }
    return f10_res, tuned_lenses_np


def probe_f11_vertical_circuitry(lc: LoadedCheckpoint, smoke: bool = False) -> dict[str, Any]:
    """F11: Generic Layer 0..L-1, Depth-Stage, Head, Substream Specialization & Causal Flow."""
    t_len = 32 if smoke else 64
    tasks = {
        "short_bigrams": _encode_batch(lc.tokenizer, _load_real_texts("blimp", lc.vocab_size, 2 if smoke else 4), max_len=t_len),
        "python_scope": _encode_batch(lc.tokenizer, _load_real_texts("python_code", lc.vocab_size, 2 if smoke else 4), max_len=t_len),
        "long_range_p3_lambada": _encode_batch(
            lc.tokenizer,
            _load_real_texts("multi_turn_p3", lc.vocab_size, 1 if smoke else 2) + _load_real_texts("lambada", lc.vocab_size, 1 if smoke else 2),
            max_len=t_len,
        ),
    }

    l_cnt = len(lc.model.layers)
    h_cab = int(lc.model.layers[0].h_cab)
    specialization: dict[str, dict[str, Any]] = {}

    for t_name, xb in tasks.items():
        lg_intact, _ = instrumented_forward(lc.model, xb, TomographyConfig(mode="intact", record_per_token_cabinet=False, compute_organ_logits=False))
        nll_0, c_0 = _seq_nll_from_logits(lg_intact, xb, lc.tokenizer.pad_id)
        base_nll = nll_0 / max(1, c_0)

        # Component ablations: l0_only (skip L1), l1_only_l0_wiped, substreams kv_only / lie_only
        comp_res: dict[str, dict[str, float]] = {}
        for comp_name, cfg in [
            ("l0_rot", TomographyConfig(mode="l1_only_l0_wiped", record_per_token_cabinet=False, compute_organ_logits=False)),
            ("layers_all_l1", TomographyConfig(mode="l0_only", record_per_token_cabinet=False, compute_organ_logits=False)),
            ("l1_kv_substream", TomographyConfig(l1_substream_mode="lie_only", record_per_token_cabinet=False, compute_organ_logits=False)),
            ("l1_lie_substream", TomographyConfig(l1_substream_mode="kv_only", record_per_token_cabinet=False, compute_organ_logits=False)),
        ]:
            lg_c, _ = instrumented_forward(lc.model, xb, cfg)
            nl, cn = _seq_nll_from_logits(lg_c, xb, lc.tokenizer.pad_id)
            zero_nll = nl / max(1, cn)
            comp_res[comp_name] = {
                "delta_nll_zero_only": float(zero_nll - base_nll),
                "nll_when_zeroed": float(zero_nll),
            }
        # Keep-only for l0_rot == zeroing L1 (l0_only), keep-only for L1 == l1_only_l0_wiped, keep-only for kv/lie substreams
        comp_res["l0_rot"]["delta_nll_keep_only"] = comp_res["layers_all_l1"]["nll_when_zeroed"] - base_nll
        comp_res["layers_all_l1"]["delta_nll_keep_only"] = comp_res["l0_rot"]["nll_when_zeroed"] - base_nll
        comp_res["l1_kv_substream"]["delta_nll_keep_only"] = comp_res["l1_lie_substream"]["nll_when_zeroed"] - base_nll
        comp_res["l1_lie_substream"]["delta_nll_keep_only"] = comp_res["l1_kv_substream"]["nll_when_zeroed"] - base_nll

        # Per-head zero-only and keep-only (batched over H heads!)
        head_entries: list[dict[str, Any]] = []
        xb_exp = xb[0:1].expand(h_cab, -1)
        lg_h0, _ = instrumented_forward(lc.model, xb[0:1], TomographyConfig(mode="intact", record_per_token_cabinet=False, compute_organ_logits=False))
        nl_h0, cn_h0 = _seq_nll_from_logits(lg_h0, xb[0:1], lc.tokenizer.pad_id)
        ref_h0 = nl_h0 / max(1, cn_h0)

        zero_masks = 1.0 - torch.eye(h_cab, dtype=torch.float32)  # [H, H]
        keep_masks = torch.eye(h_cab, dtype=torch.float32)        # [H, H]
        lg_hz, _ = instrumented_forward(lc.model, xb_exp, TomographyConfig(head_mask_bh=zero_masks, record_per_token_cabinet=False, compute_organ_logits=False))
        lg_hk, _ = instrumented_forward(lc.model, xb_exp, TomographyConfig(head_mask_bh=keep_masks, record_per_token_cabinet=False, compute_organ_logits=False))

        for hi in range(h_cab):
            nz, cz = _seq_nll_from_logits(lg_hz[hi : hi + 1], xb[0:1], lc.tokenizer.pad_id)
            nk, ck = _seq_nll_from_logits(lg_hk[hi : hi + 1], xb[0:1], lc.tokenizer.pad_id)
            head_entries.append(
                {
                    "layer": 0,
                    "head": int(hi),
                    "delta_nll_zero_only": float((nz / max(1, cz)) - ref_h0),
                    "delta_nll_keep_only": float((nk / max(1, ck)) - ref_h0),
                }
            )

        specialization[t_name] = {
            "intact_nll": float(base_nll),
            "components": comp_res,
            "per_head": head_entries,
        }

    # Causal flow tracking across internal stages + layers l_dst > l_src
    ctx_a = "Fact: Alice lives in Paris. The trains run hourly. Question: Where does Alice live? Answer:"
    ctx_b = "Fact: Alice lives in Tokyo. The trains run hourly. Question: Where does Alice live? Answer:"
    q_str = " Alice lives in"
    tok_a = (lc.tokenizer.encode(" Paris", add_bos=False) or [4])[0]
    tok_b = (lc.tokenizer.encode(" Tokyo", add_bos=False) or [5])[0]
    st_a = instrumented_encode_prefix(lc.model, torch.tensor([lc.tokenizer.encode(ctx_a, add_bos=True)], dtype=torch.long), TomographyConfig(record_per_token_cabinet=False, skip_logits=True))
    st_b = instrumented_encode_prefix(lc.model, torch.tensor([lc.tokenizer.encode(ctx_b, add_bos=True)], dtype=torch.long), TomographyConfig(record_per_token_cabinet=False, skip_logits=True))
    q_ids = torch.tensor([lc.tokenizer.encode(q_str, add_bos=False)], dtype=torch.long)

    # Identify top causal (l_src, h_src, b_src) quickly on head 0..H-1 (batch H*8)
    coords: list[tuple[int, int]] = []
    b_states: list[dict[str, Any]] = [clone_prefix_state(st_b)]
    for hi in range(h_cab):
        for bi in range(K_CAB):
            b_states.append(transplant_booth_into_state(st_a, st_b, 0, hi, bi))
            coords.append((hi, bi))
    stacked_l = [
        tuple(torch.cat([s["layer_states"][lj][ti] for s in b_states], dim=0) for ti in range(len(st_b["layer_states"][lj])))
        for lj in range(l_cnt)
    ]
    batched_st = {
        "conv_ring": torch.cat([s["conv_ring"] for s in b_states], dim=0),
        "s_rot": torch.cat([s["s_rot"] for s in b_states], dim=0),
        "layer_states": stacked_l,
        "h_l1_last": torch.cat([s["h_l1_last"] for s in b_states], dim=0),
        "h_l0_last": torch.cat([s["h_l0_last"] for s in b_states], dim=0),
        "h_stem_last": torch.cat([s["h_stem_last"] for s in b_states], dim=0),
    }
    lg_search, _ = instrumented_query_from_state(lc.model, q_ids.expand(len(b_states), -1), batched_st, TomographyConfig(record_per_token_cabinet=False, compute_organ_logits=False))
    lp_search = F.log_softmax(lg_search[:, -1, :].to(torch.float64), dim=-1)
    flips = (lp_search[:, tok_a] - lp_search[:, tok_b]).cpu().numpy()
    best_idx = int(np.argmax(flips[1:] - flips[0]))
    h_src, b_src = coords[best_idx]

    # Measure detailed stage-by-stage causal flow for (l_src=0, h_src, b_src)
    st_patch = transplant_booth_into_state(st_a, st_b, 0, h_src, b_src)
    lg_base, tr_base = instrumented_query_from_state(lc.model, q_ids, clone_prefix_state(st_b), TomographyConfig(record_per_token_cabinet=False, capture_l1_internal=True))
    lg_pat, tr_pat = instrumented_query_from_state(lc.model, q_ids, st_patch, TomographyConfig(record_per_token_cabinet=False, capture_l1_internal=True))

    tel_b = tr_base["per_layer"][0]["telemetry"]
    tel_p = tr_pat["per_layer"][0]["telemetry"]

    kv_diff = (tel_p["v_kv_seq"][0] - tel_b["v_kv_seq"][0]).to(torch.float64)            # [H, T, 32]
    wkv_diff = (tel_p["wkv2lie_seq"][0] - tel_b["wkv2lie_seq"][0]).to(torch.float64)     # [H, T, 32]
    lie_diff = (tel_p["v_hat_seq"][0] - tel_b["v_hat_seq"][0]).to(torch.float64)         # [H, T, 32]
    cab_diff = (tel_p["delta_l1_cab"][0] - tel_b["delta_l1_cab"][0]).to(torch.float64)   # [T, D]
    ffn_diff = (tel_p["delta_l1_ffn"][0] - tel_b["delta_l1_ffn"][0]).to(torch.float64)   # [T, D]

    p_b = F.softmax(lg_base[0, -1].to(torch.float64), dim=-1)
    p_p = F.softmax(lg_pat[0, -1].to(torch.float64), dim=-1)
    kl_logits = float((p_p * (torch.log(p_p + 1e-12) - torch.log(p_b + 1e-12))).sum().item())

    other_hs = [h for h in range(h_cab) if h != h_src]
    cross_head_kv = float(torch.linalg.vector_norm(kv_diff[other_hs]).item()) if other_hs else 0.0
    cross_head_lie = float(torch.linalg.vector_norm(lie_diff[other_hs]).item()) if other_hs else 0.0
    downstream_layers = [
        {
            "layer_dst": int(ld),
            "resid_l2_shift": float(torch.linalg.vector_norm((tr_pat["per_layer"][ld]["resid_out"] - tr_base["per_layer"][ld]["resid_out"]).to(torch.float64)).item()),
        }
        for ld in range(1, l_cnt)
    ]

    top_scope_head = max(
        specialization["python_scope"]["per_head"],
        key=lambda r: float(r["delta_nll_zero_only"]),
    )["head"]
    top_recall_head = max(
        specialization["long_range_p3_lambada"]["per_head"],
        key=lambda r: float(r["delta_nll_zero_only"]),
    )["head"]

    return {
        "n_layers": int(l_cnt),
        "n_heads": int(h_cab),
        "top_scope_head": int(top_scope_head),
        "top_recall_head": int(top_recall_head),
        "task_specialization": specialization,
        "causal_flow": {
            "l_src": 0,
            "h_src": int(h_src),
            "b_src": int(b_src),
            "kv_stage_l2_shift": float(torch.linalg.vector_norm(kv_diff[h_src]).item()),
            "w_kv2lie_stage_l2_shift": float(torch.linalg.vector_norm(wkv_diff[h_src]).item()),
            "lie_stage_l2_shift": float(torch.linalg.vector_norm(lie_diff[h_src]).item()),
            "cab_out_l2_shift": float(torch.linalg.vector_norm(cab_diff).item()),
            "ffn_stage_l2_shift": float(torch.linalg.vector_norm(ffn_diff).item()),
            "logits_kl_shift": kl_logits,
            "delta_logprob_flip": float(flips[1 + best_idx] - flips[0]),
            "cross_head_kv_coupling_l2": cross_head_kv,
            "cross_head_lie_coupling_l2": cross_head_lie,
            "downstream_layers_l_gt_lsrc": downstream_layers,
        },
    }


def probe_f12_spd8_ellipsoid(lc: LoadedCheckpoint, smoke: bool = False) -> dict[str, Any]:
    """F12: Precision Ellipsoid Eigen-Spectrum (empty/occupied/overflowed) & Block-Diagonal SPD8 Knockouts."""
    # Part A: Eigen-spectrum stratified by occupancy state
    k_total = 12 if smoke else 24
    cities = [
        "Paris", "Tokyo", "Berlin", "Cairo", "Lima", "Oslo", "Rome", "Seoul",
        "Prague", "Lisbon", "Vienna", "Dublin", "Madrid", "Athens", "Zurich", "Milan",
        "Boston", "Austin", "Denver", "Seattle", "Ottawa", "Sydney", "Kyoto", "Munich",
    ]
    toks: list[int] = [lc.tokenizer.bos_id]
    fact_end_pos: list[int] = []
    for k_i in range(k_total):
        toks.extend(lc.tokenizer.encode(f"Fact{k_i + 1}: E{k_i + 1}={cities[k_i]}. ", add_bos=False))
        fact_end_pos.append(len(toks) - 1)
    xb_ov = torch.tensor([toks], dtype=torch.long)
    _, tr_ov = instrumented_forward(
        lc.model, xb_ov, TomographyConfig(mode="intact", record_per_token_cabinet=True, compute_organ_logits=False, skip_logits=True)
    )
    tel_ov = tr_ov["telemetry"]
    sig_seq = tel_ov["Sigma_8x8"][0].to(torch.float64)  # [H, T, 8, 8]
    occ_seq = tel_ov["occ_seq"][0].to(torch.float64)    # [H, T, 8]
    rw_seq = tel_ov["r_write"][0].to(torch.float64)     # [H, T, 8]

    strata_eigs: dict[str, list[np.ndarray]] = {"empty": [], "occupied": [], "overflowed": []}
    # t=0 is initial prior (empty), t in fact_end_pos[:8] -> occupied, t in fact_end_pos[8:] -> overflowed
    strata_indices: list[tuple[str, list[int]]] = [
        ("empty", [0]),
        ("occupied", fact_end_pos[:8]),
        ("overflowed", fact_end_pos[8:] if len(fact_end_pos) > 8 else fact_end_pos[6:]),
    ]
    h_cab = int(sig_seq.shape[0])
    for st_name, t_list in strata_indices:
        for ti in t_list:
            for hi in range(h_cab):
                s_mat = 0.5 * (sig_seq[hi, ti] + sig_seq[hi, ti].T) + 1e-8 * torch.eye(K_STAGES, dtype=torch.float64)
                l_mat = torch.linalg.inv(s_mat)
                eigs = torch.linalg.eigvalsh(0.5 * (l_mat + l_mat.T)).cpu().numpy()
                eigs_desc = np.sort(np.maximum(eigs, 1e-12))[::-1]
                strata_eigs[st_name].append(eigs_desc)

    eigen_strata_out: dict[str, Any] = {}
    for st_name, arr_list in strata_eigs.items():
        mat = np.stack(arr_list, axis=0)
        mean_spec = mat.mean(axis=0)
        p_eig = mean_spec / (np.sum(mean_spec) + 1e-12)
        eff_rank = float(math.exp(-np.sum(p_eig * np.log(np.maximum(p_eig, 1e-12)))))
        cond_nums = mat[:, 0] / np.maximum(mat[:, -1], 1e-12)
        eigen_strata_out[st_name] = {
            "count": int(mat.shape[0]),
            "sorted_lambda_mean": [float(x) for x in mean_spec],
            "effective_rank": eff_rank,
            "condition_number_mean": float(np.mean(cond_nums)),
            "trace_precision_mean": float(np.sum(mean_spec)),
        }

    # Part B: Block-diagonal SPD8 knockouts (full_8x8, block_4x4, block_2x2, diag_1x1)
    n_dom = 2 if smoke else 4
    dom_len = 24 if smoke else 64
    xb_dom = _load_domain_eval_batches(lc, n_dom, dom_len)

    # Coupled (entity_key, attribute_value) recall prompts
    coupled_prompts = [
        ("Entity A: role=pilot, city=Paris, code=71. Entity B: role=chef, city=Tokyo, code=42. Query Entity A city=", " Paris"),
        ("Entity X: color=crimson, tool=wrench, port=8080. Entity Y: color=amber, tool=hammer, port=9000. Query Entity X tool=", " wrench"),
        ("Record R1: status=active, tier=gold, region=north. Record R2: status=paused, tier=silver, region=south. Query R1 tier=", " gold"),
        ("Item K1: shape=cube, mass=heavy, state=locked. Item K2: shape=sphere, mass=light, state=open. Query K1 state=", " locked"),
    ]
    use_coupled = coupled_prompts[:2] if smoke else coupled_prompts
    c_seqs = []
    c_starts = []
    for p_txt, a_txt in use_coupled:
        p_ids = lc.tokenizer.encode(p_txt, add_bos=True)
        a_ids = lc.tokenizer.encode(a_txt, add_bos=False) or [lc.tokenizer.eos_id]
        c_seqs.append(p_ids + a_ids)
        c_starts.append(len(p_ids))
    max_cl = max(len(s) for s in c_seqs)
    xb_coup = torch.full((len(c_seqs), max_cl), lc.tokenizer.pad_id, dtype=torch.long)
    for ii, s in enumerate(c_seqs):
        xb_coup[ii, : len(s)] = torch.tensor(s, dtype=torch.long)

    modes = ["full_8x8", "block_4x4", "block_2x2", "diag_1x1"]
    knockouts_out: dict[str, Any] = {}
    all_chol_ok = True

    for mode in modes:
        cfg = TomographyConfig(mode=mode, record_per_token_cabinet=True, compute_organ_logits=False)
        lg_dom, tr_dom = instrumented_forward(lc.model, xb_dom, cfg)
        nll_dom, cnt_dom = _seq_nll_from_logits(lg_dom, xb_dom, lc.tokenizer.pad_id)
        dom_ppl = math.exp(min(30.0, nll_dom / max(1, cnt_dom)))

        sig_all = tr_dom["telemetry"]["Sigma_8x8"].to(torch.float64)
        eigs = torch.linalg.eigvalsh(sig_all)
        min_eig = float(eigs.min().item())
        has_nan = bool(torch.isnan(sig_all).any().item() or torch.isinf(sig_all).any().item())
        try:
            _ = torch.linalg.cholesky(sig_all)
            chol_ok = (min_eig > 0.0) and (not has_nan)
        except RuntimeError:
            chol_ok = False
        if not chol_ok:
            all_chol_ok = False

        lg_coup, _ = instrumented_forward(
            lc.model, xb_coup, TomographyConfig(mode=mode, record_per_token_cabinet=False, compute_organ_logits=False)
        )
        coup_nll_sum = 0.0
        coup_cnt_sum = 0
        for ii, st_p in enumerate(c_starts):
            sl = len(c_seqs[ii])
            nl_c, cn_c = _seq_nll_from_logits(lg_coup[ii : ii + 1, :sl, :], xb_coup[ii : ii + 1, :sl], lc.tokenizer.pad_id, start_pos=st_p)
            coup_nll_sum += nl_c
            coup_cnt_sum += cn_c

        knockouts_out[mode] = {
            "domain_ppl": float(dom_ppl),
            "coupled_entity_attr_recall_nll": float(coup_nll_sum / max(1, coup_cnt_sum)),
            "cholesky_spd_ok": bool(chol_ok),
            "min_eigenvalue": float(min_eig),
        }

    return {
        "eigen_spectrum_by_occupancy": eigen_strata_out,
        "block_diagonal_knockouts": knockouts_out,
        "cholesky_spd_ok": bool(all_chol_ok),
    }


def probe_f13_write_leak_and_l0_carrier(lc: LoadedCheckpoint, smoke: bool = False) -> dict[str, Any]:
    """F13: Distractor Write-Leak Ranking, Mahalanobis Pareto Frontier & Cold L0-Wipe Diagnosis."""
    # Part A: Top-50 distractor vocabulary tokens & syntactic categories driving L1 writes
    n_leak = 2 if smoke else 6
    len_leak = 48 if smoke else 128
    xb_leak = _load_domain_split_sequences(lc, "val.bin", n_leak, len_leak, offset_frac=0.35)
    _, tr_leak = instrumented_forward(
        lc.model, xb_leak, TomographyConfig(mode="intact", record_per_token_cabinet=False, compute_organ_logits=False, skip_logits=True)
    )
    wg_leak = tr_leak["telemetry"]["write_gate"].mean(dim=1).cpu().numpy()  # [B, T]

    tok_stats: dict[int, dict[str, Any]] = {}
    cat_vals: dict[str, list[float]] = {}
    for bi in range(xb_leak.shape[0]):
        for ti in range(1, xb_leak.shape[1]):
            tid = int(xb_leak[bi, ti].item())
            if tid in (lc.tokenizer.pad_id, lc.tokenizer.bos_id, lc.tokenizer.eos_id):
                continue
            ts = lc.tokenizer.id_to_token(tid)
            cat = _classify_distractor_syntax(ts)
            w_val = float(wg_leak[bi, ti])
            cat_vals.setdefault(cat, []).append(w_val)
            if cat != "entity_or_number":
                rec = tok_stats.get(tid)
                if rec is None:
                    tok_stats[tid] = {"token_id": tid, "token": ts, "category": cat, "sum_wg": w_val, "count": 1}
                else:
                    rec["sum_wg"] += w_val
                    rec["count"] += 1

    tok_list = []
    for rec in tok_stats.values():
        tok_list.append(
            {
                "token_id": rec["token_id"],
                "token": rec["token"],
                "category": rec["category"],
                "count": rec["count"],
                "mean_write_gate": float(rec["sum_wg"] / rec["count"]),
                "total_write_mass": float(rec["sum_wg"]),
            }
        )
    top50_distractors = sorted(tok_list, key=lambda r: (-r["total_write_mass"], -r["mean_write_gate"]))[:50]
    syntax_summary = {
        cat: {
            "count": int(len(vals)),
            "mean_write_gate": float(np.mean(vals)),
            "std_ddof1": _std_ddof1(vals),
            "total_write_mass": float(np.sum(vals)),
        }
        for cat, vals in sorted(cat_vals.items())
    }

    # Part B: Mahalanobis Innovation Threshold Gate Pareto Sweep
    taus = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    tau_tensor = torch.tensor(taus, dtype=torch.float64)
    n_taus = len(taus)

    # 1. val_mixed_ppl across all 8 taus in ONE batched forward pass
    xb_val_0 = _load_domain_split_sequences(lc, "val.bin", 1, 48 if smoke else 96, offset_frac=0.55)
    xb_val_batch = xb_val_0.expand(n_taus, -1)
    lg_val_t, tr_val_t = instrumented_forward(
        lc.model,
        xb_val_batch,
        TomographyConfig(mode="intact", maha_write_threshold=tau_tensor, record_per_token_cabinet=False, compute_organ_logits=False),
    )
    wg_val_t = tr_val_t["telemetry"]["write_gate"].cpu().numpy()  # [n_taus, H, T]

    # 2. Long-context distractor haystack recall across all 8 taus in ONE batched forward pass
    fact_ids = lc.tokenizer.encode("KeyAlpha is 73. ", add_bos=True)
    filler_unit = lc.tokenizer.encode("The breeze moves across the quiet valley today. ", add_bos=False) or [4, 5, 6]
    q_pfx = lc.tokenizer.encode("Question: KeyAlpha is", add_bos=False)
    ans_ids = lc.tokenizer.encode(" 73", add_bos=False) or [4]
    haystack_len = 64 if smoke else 512
    filler_toks: list[int] = []
    while len(filler_toks) < haystack_len:
        filler_toks.extend(filler_unit)
    filler_toks = filler_toks[:haystack_len]
    haystack_ids = torch.tensor([fact_ids + filler_toks + q_pfx + ans_ids], dtype=torch.long)
    q_start = len(fact_ids) + len(filler_toks) + len(q_pfx)

    lg_hay_t, tr_hay_t = instrumented_forward(
        lc.model,
        haystack_ids.expand(n_taus, -1),
        TomographyConfig(mode="intact", maha_write_threshold=tau_tensor, record_per_token_cabinet=False, compute_organ_logits=False),
    )
    wg_hay_t = tr_hay_t["telemetry"]["write_gate"].cpu().numpy()

    pareto_sweep: list[dict[str, Any]] = []
    for ti_idx, tau_v in enumerate(taus):
        nl_v, cn_v = _seq_nll_from_logits(lg_val_t[ti_idx : ti_idx + 1], xb_val_0, lc.tokenizer.pad_id)
        ppl_v = math.exp(min(30.0, nl_v / max(1, cn_v)))
        nl_h, cn_h = _seq_nll_from_logits(lg_hay_t[ti_idx : ti_idx + 1], haystack_ids, lc.tokenizer.pad_id, start_pos=q_start)
        rec_nll = nl_h / max(1, cn_h)
        pareto_sweep.append(
            {
                "tau": float(tau_v),
                "val_mixed_ppl": float(ppl_v),
                "long_context_recall_nll": float(rec_nll),
                "haystack_len": int(haystack_len),
                "mean_write_gate_val": float(wg_val_t[ti_idx].mean()),
                "mean_write_gate_haystack": float(wg_hay_t[ti_idx].mean()),
                "frac_writes_zeroed_haystack": float(np.mean(wg_hay_t[ti_idx] < 1e-6)),
            }
        )

    # Identify Pareto-optimal points (non-dominated in (val_mixed_ppl, long_context_recall_nll))
    pareto_frontier: list[dict[str, Any]] = []
    for pt in pareto_sweep:
        dominated = any(
            (other["val_mixed_ppl"] <= pt["val_mixed_ppl"] and other["long_context_recall_nll"] <= pt["long_context_recall_nll"])
            and (other["val_mixed_ppl"] < pt["val_mixed_ppl"] or other["long_context_recall_nll"] < pt["long_context_recall_nll"])
            for other in pareto_sweep
        )
        if not dominated:
            pareto_frontier.append(pt)
    recommended = min(pareto_frontier, key=lambda p: p["long_context_recall_nll"] + 0.05 * (p["val_mixed_ppl"] - pareto_sweep[0]["val_mixed_ppl"]))

    # Optional 4k stress comparison for tau=0.0 vs recommended_tau on full run
    stress_4k: dict[str, Any] = {}
    if not smoke:
        filler_4k: list[int] = []
        while len(filler_4k) < 2048:
            filler_4k.extend(filler_unit)
        filler_4k = filler_4k[:2048]
        pfx_4k = torch.tensor([fact_ids + filler_4k], dtype=torch.long)
        q_t = torch.tensor([q_pfx + ans_ids], dtype=torch.long)
        t_pair = torch.tensor([0.0, float(recommended["tau"])], dtype=torch.float64)
        st_4k = instrumented_encode_prefix(
            lc.model,
            pfx_4k.expand(2, -1),
            TomographyConfig(mode="intact", maha_write_threshold=t_pair, record_per_token_cabinet=False, skip_logits=True),
        )
        lg_q4k, _ = instrumented_query_from_state(
            lc.model,
            q_t.expand(2, -1),
            st_4k,
            TomographyConfig(mode="intact", maha_write_threshold=t_pair, record_per_token_cabinet=False, compute_organ_logits=False),
        )
        n0, c0 = _seq_nll_from_logits(lg_q4k[0:1], q_t, lc.tokenizer.pad_id, start_pos=len(q_pfx))
        n1, c1 = _seq_nll_from_logits(lg_q4k[1:2], q_t, lc.tokenizer.pad_id, start_pos=len(q_pfx))
        stress_4k = {
            "haystack_len": 2048,
            "tau_0_recall_nll": float(n0 / max(1, c0)),
            "tau_rec_recall_nll": float(n1 / max(1, c1)),
            "recommended_tau": float(recommended["tau"]),
        }

    # Part C: Cold L0-wipe NLL spike diagnosis (separating mean/norm shift vs rotary phase misalignment)
    xb_corp = _load_domain_split_sequences(lc, "val.bin", 2 if smoke else 4, 32 if smoke else 64, offset_frac=0.7)
    _, tr_corp = instrumented_forward(lc.model, xb_corp, TomographyConfig(mode="intact", record_per_token_cabinet=False, skip_logits=True))
    mean_hl0 = tr_corp["h_l0"].mean(dim=(0, 1), keepdim=True)  # [1, 1, D]
    mean_srot = tr_corp["s_rot"].mean(dim=0, keepdim=True)

    l0_lag = 32 if smoke else 256
    filler_l0: list[int] = []
    while len(filler_l0) < l0_lag:
        filler_l0.extend(filler_unit)
    filler_l0 = filler_l0[:l0_lag]
    pfx_l0 = torch.tensor([fact_ids + filler_l0], dtype=torch.long)
    q_t = torch.tensor([q_pfx + ans_ids], dtype=torch.long)
    st_intact = instrumented_encode_prefix(lc.model, pfx_l0, TomographyConfig(mode="intact", record_per_token_cabinet=False, skip_logits=True))

    # (e) intact
    lg_intact, tr_intact = instrumented_query_from_state(lc.model, q_t, clone_prefix_state(st_intact), TomographyConfig(mode="intact", record_per_token_cabinet=False, compute_organ_logits=False))
    n_int, c_int = _seq_nll_from_logits(lg_intact, q_t, lc.tokenizer.pad_id, start_pos=len(q_pfx))
    nll_intact = n_int / max(1, c_int)

    # (a) cold_zero_l0 (F6 mode: l1_only_l0_wiped -> h_l0 = h_stem)
    lg_cold, tr_cold = instrumented_query_from_state(lc.model, q_t, clone_prefix_state(st_intact), TomographyConfig(mode="l1_only_l0_wiped", record_per_token_cabinet=False, compute_organ_logits=False))
    n_cld, c_cld = _seq_nll_from_logits(lg_cold, q_t, lc.tokenizer.pad_id, start_pos=len(q_pfx))
    nll_cold = n_cld / max(1, c_cld)

    # (b) stationary_mean_l0 (replace wiped h_l0 with corpus stationary mean_hl0)
    ld_stat = _compute_head_logits_and_shares(
        lc.model,
        tr_cold["h_stem"],
        mean_hl0.expand_as(tr_cold["h_l0"]),
        tr_cold["h_l1"],
        torch.zeros_like(tr_cold["h_stem"]),
        tr_cold["per_layer"][-1]["raw_delta_l1"],
        compute_organ_logits=False,
    )
    n_st, c_st = _seq_nll_from_logits(ld_stat["logits_final"], q_t, lc.tokenizer.pad_id, start_pos=len(q_pfx))
    nll_stat_mean = n_st / max(1, c_st)

    # Also cold_zero_srot (s_rot=0, L0 runs on query) and stationary_mean_srot
    st_zsrot = clone_prefix_state(st_intact)
    st_zsrot["s_rot"].zero_()
    lg_zsrot, _ = instrumented_query_from_state(lc.model, q_t, st_zsrot, TomographyConfig(record_per_token_cabinet=False, compute_organ_logits=False))
    n_zs, c_zs = _seq_nll_from_logits(lg_zsrot, q_t, lc.tokenizer.pad_id, start_pos=len(q_pfx))
    nll_cold_srot = n_zs / max(1, c_zs)

    st_msrot = clone_prefix_state(st_intact)
    st_msrot["s_rot"] = mean_srot.clone()
    lg_msrot, _ = instrumented_query_from_state(lc.model, q_t, st_msrot, TomographyConfig(record_per_token_cabinet=False, compute_organ_logits=False))
    n_ms, c_ms = _seq_nll_from_logits(lg_msrot, q_t, lc.tokenizer.pad_id, start_pos=len(q_pfx))
    nll_stat_srot = n_ms / max(1, c_ms)

    # (c) warmup_4tok_l0 & (d) warmup_8tok_l0 (wipe L0 s_rot=0, preserve L1, warm up L0 on 4 or 8 tokens)
    wu_toks = filler_unit[:8]
    warmup_nlls: dict[int, float] = {}
    warmup_hl0_cos: dict[int, float] = {}
    for nw in (4, 8):
        st_wu = clone_prefix_state(st_intact)
        st_wu["s_rot"].zero_()
        w_ids = torch.tensor([wu_toks[:nw]], dtype=torch.long)
        _, tr_wu = instrumented_query_from_state(lc.model, w_ids, clone_prefix_state(st_wu), TomographyConfig(skip_l1=True, record_per_token_cabinet=False, skip_logits=True))
        st_wu["s_rot"] = tr_wu["s_rot"]
        st_wu["conv_ring"] = tr_wu["conv_ring"]
        lg_wu, tr_q_wu = instrumented_query_from_state(lc.model, q_t, st_wu, TomographyConfig(record_per_token_cabinet=False, compute_organ_logits=False))
        n_wu, c_wu = _seq_nll_from_logits(lg_wu, q_t, lc.tokenizer.pad_id, start_pos=len(q_pfx))
        warmup_nlls[nw] = n_wu / max(1, c_wu)
        warmup_hl0_cos[nw] = _cosine_np(tr_q_wu["h_l0"][0, -1].cpu().numpy(), tr_intact["h_l0"][0, -1].cpu().numpy())

    # Quantify mean/norm shift vs phase carrier misalignment
    hl0_intact_np = tr_intact["h_l0"][0, -1].cpu().numpy()
    hl0_cold_np = tr_cold["h_l0"][0, -1].cpu().numpy()
    norm_intact = float(np.linalg.norm(hl0_intact_np))
    norm_cold = float(np.linalg.norm(hl0_cold_np))
    mean_norm_shift_nats = float(nll_cold - nll_stat_mean)
    phase_carrier_nats = float(nll_stat_mean - nll_intact)

    l0_recovery_diag = {
        "lag_tokens": int(l0_lag),
        "modes_nll": {
            "cold_zero_l0": float(nll_cold),
            "stationary_mean_l0": float(nll_stat_mean),
            "warmup_4tok_l0": float(warmup_nlls[4]),
            "warmup_8tok_l0": float(warmup_nlls[8]),
            "intact": float(nll_intact),
            "cold_zero_srot": float(nll_cold_srot),
            "stationary_mean_srot": float(nll_stat_srot),
        },
        "attribution": {
            "total_spike_nats": float(nll_cold - nll_intact),
            "mean_norm_distribution_shift_nats": mean_norm_shift_nats,
            "rotary_phase_carrier_nats": phase_carrier_nats,
            "mean_norm_shift_frac": float(mean_norm_shift_nats / max(1e-8, nll_cold - nll_intact)),
            "phase_carrier_frac": float(phase_carrier_nats / max(1e-8, nll_cold - nll_intact)),
            "h_l0_norm_intact": norm_intact,
            "h_l0_norm_cold_wiped": norm_cold,
            "h_l0_norm_ratio_cold_to_intact": float(norm_cold / max(1e-12, norm_intact)),
            "h_l0_cos_cold_to_intact": _cosine_np(hl0_cold_np, hl0_intact_np),
            "h_l0_cos_warmup4_to_intact": warmup_hl0_cos[4],
            "h_l0_cos_warmup8_to_intact": warmup_hl0_cos[8],
        },
    }

    return {
        "top50_distractor_tokens": top50_distractors,
        "distractor_write_by_syntax": syntax_summary,
        "mahalanobis_threshold_sweep": pareto_sweep,
        "pareto_frontier": pareto_frontier,
        "recommended_tau": float(recommended["tau"]),
        "stress_4k": stress_4k,
        "l0_wipe_recovery": l0_recovery_diag,
    }


_CATEGORICAL_INT_KEYS: frozenset[str] = frozenset(
    {
        "sink_booth",
        "explorer_head",
        "explorer_layer",
        "layer",
        "head",
        "l_src",
        "h_src",
        "b_src",
        "top_scope_head",
        "top_recall_head",
        "layer_dst",
    }
)


def _categorical_rollup(vals: list[Any]) -> dict[str, Any]:
    counts = Counter(vals)
    mode_val = counts.most_common(1)[0][0]
    return {
        "per_seed": list(vals),
        "consensus_or_mode": mode_val,
        "counts": {str(k): int(v) for k, v in sorted(counts.items(), key=lambda kv: str(kv[0]))},
    }


def _aggregate_3seed_ddof1(items: list[Any], key_name: str = "") -> Any:
    """Recursively aggregate numeric leaves (ddof=1) and discrete categorical/string fields across seeds."""
    first = items[0]
    if isinstance(first, bool):
        return all(bool(x) for x in items)
    if key_name in _CATEGORICAL_INT_KEYS and all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in items):
        return _categorical_rollup([int(x) for x in items])
    if isinstance(first, str) and all(isinstance(x, str) for x in items):
        return _categorical_rollup([str(x) for x in items])
    if isinstance(first, (int, float)):
        arr = np.asarray([float(x) for x in items], dtype=np.float64)
        return {
            "mean": float(arr.mean()),
            "std_ddof1": float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0,
        }
    if isinstance(first, dict):
        out: dict[str, Any] = {}
        for k in first:
            if k in ("polarity_scatter", "cabinet_matrix", "top50_distractor_tokens"):
                continue
            if all(isinstance(it, dict) and k in it for it in items):
                out[k] = _aggregate_3seed_ddof1([it[k] for it in items], key_name=str(k))
        return out
    if isinstance(first, list):
        if not first:
            return []
        if isinstance(first[0], (int, float)):
            arr = np.asarray([[float(v) for v in it] for it in items], dtype=np.float64)
            return {
                "mean": [float(v) for v in arr.mean(axis=0)],
                "std_ddof1": [float(v) for v in (np.std(arr, axis=0, ddof=1) if arr.shape[0] >= 2 else np.zeros(arr.shape[1]))],
            }
        if isinstance(first[0], dict) and len({len(it) for it in items}) == 1:
            return [_aggregate_3seed_ddof1([it[idx] for it in items], key_name=key_name) for idx in range(len(first))]
    return first


def run_all_probes_f9_f13(lc: LoadedCheckpoint, *, smoke: bool = False) -> dict[str, Any]:
    """Run all 5 Stage F2 probes (F9..F13) deterministically under zero_grad."""
    torch.manual_seed(0)
    np.random.seed(0)
    f9 = probe_f9_polarity_geometry(lc, smoke=smoke)
    f10, _ = probe_f10_depth_and_sink_autopsy(lc, smoke=smoke)
    f11 = probe_f11_vertical_circuitry(lc, smoke=smoke)
    f12 = probe_f12_spd8_ellipsoid(lc, smoke=smoke)
    f13 = probe_f13_write_leak_and_l0_carrier(lc, smoke=smoke)
    return {"f9": f9, "f10": f10, "f11": f11, "f12": f12, "f13": f13}


def run_stage_f2_suite(
    *,
    out_dir: Path = DEFAULT_F2_OUT_DIR,
    checkpoints: list[str] | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Execute Stage F2 deep geometry probes across checkpoints and write atomic JSONs."""
    enforce_strict_fp32()
    t_start = time.perf_counter()
    if checkpoints:
        ckpt_ids: list[str] = []
        for item in checkpoints:
            for tok in str(item).split(","):
                t = tok.strip()
                if t:
                    if t not in CHECKPOINT_SPECS:
                        raise ValueError(f"Unknown checkpoint_id={t!r}; allowed={sorted(CHECKPOINT_SPECS.keys())}")
                    ckpt_ids.append(t)
    elif smoke:
        ckpt_ids = ["stage_e_M_1M"]
    else:
        ckpt_ids = list(DEFAULT_F2_CHECKPOINTS)

    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_out: dict[str, Any] = {}
    all_zero_grad = True

    for cid in ckpt_ids:
        t_c0 = time.perf_counter()
        lc = load_imm_purelm_checkpoint(cid)
        probe_res, zg_info = run_zero_grad_verified(lc.model, run_all_probes_f9_f13, lc, smoke=smoke)
        if not bool(zg_info.get("zero_grad_enforced", False)):
            all_zero_grad = False
        elapsed_s = time.perf_counter() - t_c0

        ckpt_payload = {
            "schema": SCHEMA_STAGE_F2_SUMMARY,
            "checkpoint_id": cid,
            "meta": {
                "tier": lc.tier,
                "vocab_size": lc.vocab_size,
                "stage": lc.stage,
                "step": lc.step,
                "tokens_done": lc.tokens_done,
                "ckpt_sha256": lc.ckpt_sha256,
                "param_sha256": lc.param_sha256,
                "strict_load": lc.strict_load,
                "elapsed_sec": float(elapsed_s),
            },
            "zero_grad_enforced": bool(zg_info["zero_grad_enforced"]),
            "signed_by_model": SIGNED_BY_MODEL,
            **probe_res,
        }
        _atomic_write_json(out_dir / f"{cid}.json", ckpt_payload)
        checkpoints_out[cid] = {
            "meta": ckpt_payload["meta"],
            "zero_grad_enforced": ckpt_payload["zero_grad_enforced"],
            "f9": probe_res["f9"],
            "f10": probe_res["f10"],
            "f11": probe_res["f11"],
            "f12": probe_res["f12"],
            "f13": probe_res["f13"],
        }

    xl10m_rollup: dict[str, Any] = {}
    if all(sid in checkpoints_out for sid in XL10M_3SEED_IDS):
        seed_payloads = [
            {k: checkpoints_out[sid][k] for k in ("f9", "f10", "f11", "f12", "f13")}
            for sid in XL10M_3SEED_IDS
        ]
        n_heads_s = len(seed_payloads[0]["f10"]["sink_autopsy_rollup"])
        per_head_sinks = []
        for hi in range(n_heads_s):
            sb_vals = [int(sp["f10"]["sink_autopsy_rollup"][hi]["sink_booth"]) for sp in seed_payloads]
            cl_vals = [str(sp["f10"]["sink_autopsy_rollup"][hi]["classification"]) for sp in seed_payloads]
            per_head_sinks.append(
                {
                    "head": int(hi),
                    "per_seed_sink_booths": sb_vals,
                    "sink_booth_consensus_or_mode": _categorical_rollup(sb_vals)["consensus_or_mode"],
                    "per_seed_classifications": cl_vals,
                    "classification_consensus_or_mode": _categorical_rollup(cl_vals)["consensus_or_mode"],
                }
            )
        exp_heads = [int(sp["f9"]["space3_l1_spd8_booths"]["explorer_head"]) for sp in seed_payloads]
        scope_heads = [int(sp["f11"]["top_scope_head"]) for sp in seed_payloads]
        recall_heads = [int(sp["f11"]["top_recall_head"]) for sp in seed_payloads]
        xl10m_rollup = {
            "seeds": list(XL10M_3SEED_IDS),
            "ddof": 1,
            "categorical_summary": {
                "per_seed_explorer_heads": exp_heads,
                "explorer_head_consensus_or_mode": _categorical_rollup(exp_heads)["consensus_or_mode"],
                "per_seed_top_scope_heads": scope_heads,
                "top_scope_head_consensus_or_mode": _categorical_rollup(scope_heads)["consensus_or_mode"],
                "per_seed_top_recall_heads": recall_heads,
                "top_recall_head_consensus_or_mode": _categorical_rollup(recall_heads)["consensus_or_mode"],
                "per_seed_sink_booths": [h["per_seed_sink_booths"] for h in per_head_sinks],
                "per_seed_classifications": [h["per_seed_classifications"] for h in per_head_sinks],
                "sink_autopsy_by_head": per_head_sinks,
            },
            "metrics": _aggregate_3seed_ddof1(seed_payloads),
        }

    summary = {
        "schema": SCHEMA_STAGE_F2_SUMMARY,
        "smoke": bool(smoke),
        "generated_utc": _utc_now_iso(),
        "elapsed_sec": float(time.perf_counter() - t_start),
        "zero_grad_enforced": bool(all_zero_grad),
        "signed_by_model": SIGNED_BY_MODEL,
        "xl10m_3seed_ddof1": xl10m_rollup,
        "checkpoints": checkpoints_out,
    }
    _atomic_write_json(out_dir / "stage_f2_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IMM v1.38 Stage F2 Deep Internal Tomography & Polarity Geometry")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_F2_OUT_DIR)
    parser.add_argument("--checkpoints", nargs="*", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    summary = run_stage_f2_suite(
        out_dir=Path(args.out_dir),
        checkpoints=args.checkpoints,
        smoke=bool(args.smoke),
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "checkpoints": list(summary["checkpoints"].keys()),
                "has_xl10m_3seed_ddof1": bool(summary["xl10m_3seed_ddof1"]),
                "elapsed_sec": round(summary["elapsed_sec"], 3),
                "zero_grad_enforced": summary["zero_grad_enforced"],
                "signed_by_model": summary["signed_by_model"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
