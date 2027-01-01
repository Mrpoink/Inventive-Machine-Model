"""All 8 White-Box Mechanistic Probes (F1..F8) for IMM-PureLM Stage F."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_36_scaling.models_1_36 import K_CAB, K_STAGES
from imm_v1_38_precursor.models_1_38 import _fp64_tied_logits
from imm_v1_38_stage_e.stage_e_corpus import DEFAULT_E2_DIR, DEFAULT_STAGE_E_CORPUS_DIR
from imm_v1_38_stage_f.tomography_core import (
    LoadedCheckpoint,
    TomographyConfig,
    clone_prefix_state,
    decode_booth_vocabulary,
    instrumented_encode_prefix,
    instrumented_forward,
    instrumented_query_from_state,
    transplant_booth_into_state,
)


def _std_ddof1(vals: list[float] | np.ndarray) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    return float(np.std(arr, ddof=1))


def _gini(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64).ravel()
    arr = np.maximum(arr, 0.0)
    s = float(arr.sum())
    if s <= 1e-12 or arr.size == 0:
        return 0.0
    arr_sorted = np.sort(arr)
    n = float(arr_sorted.size)
    idx = np.arange(1, arr_sorted.size + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * arr_sorted) / (n * s)) - (n + 1.0) / n)


def _auroc_rank(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact deterministic Mann-Whitney AUROC without external dependencies."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    pos = ys[yt == 1]
    neg = ys[yt == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return wins / float(pos.size * neg.size)


def compute_sequence_grouped_folds(
    group_ids: np.ndarray,
    n_folds: int = 5,
) -> tuple[np.ndarray, list[tuple[set[int], set[int]]]]:
    """Assign deterministic sequence-grouped folds and verify disjoint train/val group IDs."""
    g_arr = np.asarray(group_ids, dtype=np.int64).ravel()
    unique_groups = np.unique(g_arr)
    if int(unique_groups.size) < int(n_folds):
        raise ValueError(
            f"Sequence-grouped {n_folds}-fold CV requires >= {n_folds} distinct sequences, got {unique_groups.size}"
        )
    group_to_fold = {int(g): int(idx % int(n_folds)) for idx, g in enumerate(unique_groups)}
    folds = np.array([group_to_fold[int(g)] for g in g_arr], dtype=np.int64)
    fold_pairs: list[tuple[set[int], set[int]]] = []
    for f in range(int(n_folds)):
        tr = folds != f
        va = folds == f
        tr_groups = {int(g) for g in g_arr[tr]}
        va_groups = {int(g) for g in g_arr[va]}
        if not tr_groups.isdisjoint(va_groups):
            raise RuntimeError(f"Sequence leakage in fold {f}: overlap={tr_groups & va_groups}")
        fold_pairs.append((tr_groups, va_groups))
    return folds, fold_pairs


def _ridge_cv_5fold(
    x: np.ndarray,
    y: np.ndarray,
    *,
    is_classification: bool,
    alpha: float = 1.0,
    group_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Deterministic sequence-grouped 5-fold CV ridge probe (no sklearn dependency)."""
    x_arr = np.asarray(x, dtype=np.float64)
    n = int(x_arr.shape[0])
    if n < 10:
        return {
            "cv_r2": 0.0,
            "cv_acc": 0.0,
            "cv_auroc": 0.5,
            "n_samples": float(n),
            "cv_grouping": "by_sequence_id" if group_ids is not None else "token_strided",
            "zero_seq_leakage_verified": bool(group_ids is not None),
        }

    if group_ids is not None:
        folds, fold_pairs = compute_sequence_grouped_folds(group_ids, n_folds=5)
        n_groups = len({int(g) for g in np.asarray(group_ids, dtype=np.int64).ravel()})
        zero_leak_ok = all(tr_g.isdisjoint(va_g) and len(va_g) >= 2 for tr_g, va_g in fold_pairs)
        cv_grouping = "by_sequence_id"
    else:
        perm = np.arange(n, dtype=np.int64)
        folds = perm % 5
        n_groups = 0
        zero_leak_ok = False
        cv_grouping = "token_strided"
    d = int(x_arr.shape[1])

    if is_classification:
        y_int = np.asarray(y, dtype=np.int64).ravel()
        classes = np.unique(y_int)
        n_cls = int(classes.size)
        if n_cls < 2:
            return {
                "cv_r2": 0.0,
                "cv_acc": 1.0,
                "cv_auroc": 0.5,
                "n_samples": float(n),
                "n_groups": int(n_groups),
                "cv_grouping": cv_grouping,
                "zero_seq_leakage_verified": bool(zero_leak_ok),
            }
        y_oh = np.zeros((n, n_cls), dtype=np.float64)
        cls_map = {int(c): i for i, c in enumerate(classes)}
        for i, c in enumerate(y_int):
            y_oh[i, cls_map[int(c)]] = 1.0
        preds_all = np.zeros((n, n_cls), dtype=np.float64)
        for f in range(5):
            tr = folds != f
            va = folds == f
            if not np.any(tr) or not np.any(va):
                continue
            x_tr, x_va = x_arr[tr], x_arr[va]
            mu = x_tr.mean(axis=0, keepdims=True)
            sd = x_tr.std(axis=0, keepdims=True) + 1e-6
            x_tr_n = (x_tr - mu) / sd
            x_va_n = (x_va - mu) / sd
            x_tr_b = np.concatenate([x_tr_n, np.ones((x_tr_n.shape[0], 1))], axis=1)
            x_va_b = np.concatenate([x_va_n, np.ones((x_va_n.shape[0], 1))], axis=1)
            reg = alpha * np.eye(d + 1, dtype=np.float64)
            reg[-1, -1] = 1e-6
            w = np.linalg.solve(x_tr_b.T @ x_tr_b + reg, x_tr_b.T @ y_oh[tr])
            preds_all[va] = x_va_b @ w
        pred_cls = np.array([int(classes[i]) for i in np.argmax(preds_all, axis=1)], dtype=np.int64)
        acc = float(np.mean(pred_cls == y_int))
        ss_res = float(np.sum((y_oh - preds_all) ** 2))
        ss_tot = float(np.sum((y_oh - y_oh.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
        r2 = float(1.0 - ss_res / ss_tot)
        auroc = _auroc_rank((y_int == int(classes[-1])).astype(np.int64), preds_all[:, -1]) if n_cls == 2 else acc
        return {
            "cv_r2": r2,
            "cv_acc": acc,
            "cv_auroc": float(auroc),
            "n_samples": float(n),
            "n_groups": int(n_groups),
            "cv_grouping": cv_grouping,
            "zero_seq_leakage_verified": bool(zero_leak_ok),
        }

    y_f = np.asarray(y, dtype=np.float64).ravel()
    preds_f = np.zeros(n, dtype=np.float64)
    for f in range(5):
        tr = folds != f
        va = folds == f
        if not np.any(tr) or not np.any(va):
            continue
        x_tr, x_va = x_arr[tr], x_arr[va]
        mu = x_tr.mean(axis=0, keepdims=True)
        sd = x_tr.std(axis=0, keepdims=True) + 1e-6
        x_tr_n = (x_tr - mu) / sd
        x_va_n = (x_va - mu) / sd
        x_tr_b = np.concatenate([x_tr_n, np.ones((x_tr_n.shape[0], 1))], axis=1)
        x_va_b = np.concatenate([x_va_n, np.ones((x_va_n.shape[0], 1))], axis=1)
        reg = alpha * np.eye(d + 1, dtype=np.float64)
        reg[-1, -1] = 1e-6
        w = np.linalg.solve(x_tr_b.T @ x_tr_b + reg, x_tr_b.T @ y_f[tr])
        preds_f[va] = x_va_b @ w
    ss_res = float(np.sum((y_f - preds_f) ** 2))
    ss_tot = float(np.sum((y_f - y_f.mean()) ** 2)) + 1e-12
    r2 = float(1.0 - ss_res / ss_tot)
    acc = float(np.mean(np.rint(preds_f) == np.rint(y_f)))
    return {
        "cv_r2": r2,
        "cv_acc": acc,
        "cv_auroc": 0.5,
        "n_samples": float(n),
        "n_groups": int(n_groups),
        "cv_grouping": cv_grouping,
        "zero_seq_leakage_verified": bool(zero_leak_ok),
    }


def _encode_batch(
    tokenizer: Any,
    texts: list[str],
    max_len: int,
) -> torch.Tensor:
    seqs = [tokenizer.encode(t, add_bos=True)[:max_len] for t in texts]
    m_len = max(len(s) for s in seqs)
    xb = torch.full((len(seqs), m_len), tokenizer.pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        xb[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return xb


def _load_real_texts(kind: str, vocab_size: int, n_items: int) -> list[str]:
    """Load real benchmark texts when Stage E files exist, or curated non-synthetic texts for Stage C/D."""
    if vocab_size >= 16384:
        if kind == "blimp":
            p = DEFAULT_E2_DIR / "blimp.jsonl"
            if p.exists():
                out: list[str] = []
                with p.open("r", encoding="utf-8") as fh:
                    for i, line in enumerate(fh):
                        if i % 50 == 0:
                            out.append(str(json.loads(line)["sentence_good"]))
                            if len(out) >= n_items:
                                return out
        elif kind == "lambada":
            p = DEFAULT_E2_DIR / "lambada.jsonl"
            if p.exists():
                out = []
                with p.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        out.append(str(json.loads(line)["text"]))
                        if len(out) >= n_items:
                            return out

    fallbacks: dict[str, list[str]] = {
        "blimp": [
            "The keys to the cabinet are on the table near the door.",
            "Every student who finished the assignment received full credit.",
            "Neither the manager nor the engineers were ready for the audit.",
            "The books that she bought yesterday have already arrived.",
        ],
        "lambada": [
            "Marcus walked down the quiet hallway and opened the heavy wooden door. Inside the dusty study sat the old brass compass he had searched for all summer. He picked up the",
            "Elena checked the pressure gauge on the steam boiler before turning the main valve. The needle rose steadily until the whistle blew across the",
            "After three hours of debugging the parser, Jonah noticed a missing semicolon on line forty. He added the character and ran the test suite again. Every single test",
            "The ferry pulled away from the harbor as the fog rolled over the cliffs. Passengers gathered along the railing to watch the lighthouse beam cut through the",
        ],
        "multi_turn_p3": [
            "User: Set project status to active and owner to Maya.\nAssistant: Updated status to active and owner to Maya.\nUser: Who owns the project now?\nAssistant: The project owner is Maya.",
            "User: Remember that server port is 8443 and tls is enabled.\nAssistant: Noted port 8443 with tls enabled.\nUser: Which port should we bind?\nAssistant: Bind port 8443.",
            "User: Store warehouse city as Seattle.\nAssistant: Stored Seattle.\nUser: Actually change warehouse city to Denver.\nAssistant: Updated warehouse city to Denver.",
            "User: Alpha code is 914 and beta code is 208.\nAssistant: Recorded both codes.\nUser: Repeat alpha code.\nAssistant: Alpha code is 914.",
        ],
        "few_shot_icl": [
            "map: oak -> tree\nmap: trout -> fish\nmap: granite -> rock\nmap: hawk -> bird\nmap: pine ->",
            "code: red => 1\ncode: blue => 2\ncode: green => 3\ncode: gold => 4\ncode: blue =>",
            "pair: France -> Paris\npair: Japan -> Tokyo\npair: Peru -> Lima\npair: Egypt -> Cairo\npair: Japan ->",
            "op: add(2,3) = 5\nop: add(4,1) = 5\nop: add(6,2) = 8\nop: add(5,4) = 9\nop: add(6,2) =",
        ],
        "python_code": [
            "def compute_norm(vec):\n    total = 0.0\n    for x in vec:\n        total += x * x\n    return total ** 0.5\n",
            "class RingBuffer:\n    def __init__(self, cap):\n        self.cap = cap\n        self.items = []\n    def push(self, v):\n        if len(self.items) >= self.cap:\n            self.items.pop(0)\n        self.items.append(v)\n",
            "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n    return -1\n",
            "def flatten_dict(d, prefix=''):\n    out = {}\n    for k, v in d.items():\n        key = f'{prefix}.{k}' if prefix else k\n        out[key] = v\n    return out\n",
        ],
    }
    return fallbacks[kind][:n_items]


def _seq_nll_from_logits(logits: torch.Tensor, ids: torch.Tensor, pad_id: int, start_pos: int = 0) -> tuple[float, int]:
    """Compute exact next-token NLL sum and token count over positions >= start_pos."""
    lp = F.log_softmax(logits[:, :-1, :].to(torch.float64), dim=-1)
    tgt = ids[:, 1:]
    valid = (tgt != pad_id).clone()
    if start_pos > 1:
        valid[:, : start_pos - 1] = False
    tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    nll = float(-(tok_lp * valid.to(tok_lp.dtype)).sum().item())
    cnt = int(valid.sum().item())
    return nll, cnt


def probe_f1_logit_lens(lc: LoadedCheckpoint, smoke: bool = False) -> dict[str, Any]:
    """F1 (WHERE): Organ & Layer Logit Lens across 5 stimulus families."""
    families = [
        "local_grammar_blimp",
        "long_discourse_lambada",
        "multi_turn_p3",
        "few_shot_icl",
        "python_code",
    ]
    kind_map = {
        "local_grammar_blimp": "blimp",
        "long_discourse_lambada": "lambada",
        "multi_turn_p3": "multi_turn_p3",
        "few_shot_icl": "few_shot_icl",
        "python_code": "python_code",
    }
    n_prompts = 2 if smoke else 4
    max_len = 28 if smoke else 96

    fam_results: dict[str, Any] = {}
    all_l0_shares: list[float] = []
    all_l1_shares: list[float] = []
    all_ffn_shares: list[float] = []
    max_add_err = 0.0

    for fam in families:
        texts = _load_real_texts(kind_map[fam], lc.vocab_size, n_prompts)
        xb = _encode_batch(lc.tokenizer, texts, max_len=max_len)
        logits_final, trace = instrumented_forward(
            lc.model, xb, TomographyConfig(mode="intact", record_per_token_cabinet=False)
        )
        valid = trace["valid_tok"]
        v_f = valid.to(torch.float64)
        denom = float(v_f.sum().item()) + 1e-12

        p_final = F.softmax(logits_final.to(torch.float64), dim=-1)
        log_p_final = F.log_softmax(logits_final.to(torch.float64), dim=-1)
        _, top1_final = torch.topk(logits_final, k=1, dim=-1)

        hl = trace["head_logits"]
        l0_norm = torch.linalg.vector_norm(hl["logits_l0"].to(torch.float64), dim=-1)
        l1_norm = torch.linalg.vector_norm(hl["logits_l1"].to(torch.float64), dim=-1)
        ffn_norm = torch.linalg.vector_norm(hl["logits_ffn"].to(torch.float64), dim=-1)
        tot_norm = l0_norm + l1_norm + ffn_norm + 1e-12
        l0_share = float(((l0_norm / tot_norm) * v_f).sum().item() / denom)
        l1_share = float(((l1_norm / tot_norm) * v_f).sum().item() / denom)
        ffn_share = float(((ffn_norm / tot_norm) * v_f).sum().item() / denom)

        per_layer_out: list[dict[str, Any]] = []
        agree_depth = float(len(trace["per_layer"]))
        for pl in trace["per_layer"]:
            li = int(pl["layer"])
            head_vec_err = float(
                (pl["resid_out"] - (pl["resid_in"] + pl["delta_l0"] + pl["delta_l1"] + pl["delta_ffn"]))
                .abs()
                .max()
                .item()
            )
            telescoped_logits = (
                hl["logits_base"] + hl["logits_l0"] + hl["logits_l1"] + hl["logits_ffn"]
            )
            add_err = float((logits_final - telescoped_logits).abs().max().item())
            if add_err > max_add_err:
                max_add_err = add_err

            resid_logits = _fp64_tied_logits(
                pl["resid_out"], lc.model.emb.weight, lc.model.lm_scale
            )
            log_p_layer = F.log_softmax(resid_logits.to(torch.float64), dim=-1)
            kl_tok = (p_final * (log_p_final - log_p_layer)).sum(dim=-1)
            kl_mean = float((kl_tok * v_f).sum().item() / denom)

            log_p_stem = F.log_softmax(hl["logits_base"].to(torch.float64), dim=-1)
            stem_kl_mean = float(((p_final * (log_p_final - log_p_stem)).sum(dim=-1) * v_f).sum().item() / denom)

            _, top1_layer = torch.topk(resid_logits, k=1, dim=-1)
            agree_rate = float((((top1_layer == top1_final).squeeze(-1)).to(torch.float64) * v_f).sum().item() / denom)
            if agree_rate >= 0.5 and agree_depth > float(li):
                agree_depth = float(li)

            per_layer_out.append(
                {
                    "layer": li,
                    "kl_to_final": kl_mean,
                    "stem_kl_to_final": stem_kl_mean,
                    "top1_agreement": agree_rate,
                    "l0_logit_share": l0_share,
                    "l1_logit_share": l1_share,
                    "ffn_logit_share": ffn_share,
                    "additivity_max_err": add_err,
                    "head_vec_telescoping_err": head_vec_err,
                }
            )

        fam_results[fam] = {
            "per_layer": per_layer_out,
            "top1_agreement_depth": agree_depth,
            "l0_logit_share": l0_share,
            "l1_logit_share": l1_share,
            "ffn_logit_share": ffn_share,
        }
        all_l0_shares.append(l0_share)
        all_l1_shares.append(l1_share)
        all_ffn_shares.append(ffn_share)

    return {
        "families": fam_results,
        "mean_l0_logit_share": float(np.mean(all_l0_shares)),
        "mean_l1_logit_share": float(np.mean(all_l1_shares)),
        "mean_ffn_logit_share": float(np.mean(all_ffn_shares)),
        "max_additivity_err": float(max_add_err),
    }


def probe_f2_booth_transplant(lc: LoadedCheckpoint, smoke: bool = False) -> dict[str, Any]:
    """F2 (WHERE): Causal single-booth counterfactual transplantation (L x H x 8)."""
    pairs = [
        (
            "Fact: Alice lives in Paris. The weather is calm and trains run hourly. Question: Where does Alice live? Answer:",
            "Fact: Alice lives in Tokyo. The weather is calm and trains run hourly. Question: Where does Alice live? Answer:",
            " Alice lives in",
            " Paris",
            " Tokyo",
        ),
        (
            "Fact: Bob works as a doctor. The clinic opens early on Mondays. Question: What is Bob's job? Answer:",
            "Fact: Bob works as a pilot. The clinic opens early on Mondays. Question: What is Bob's job? Answer:",
            " Bob works as a",
            " doctor",
            " pilot",
        ),
        (
            "def run():\n    rate = 17\n    total = 100\n    step = 2\n    return rate\n# expected rate:",
            "def run():\n    rate = 42\n    total = 100\n    step = 2\n    return rate\n# expected rate:",
            " ",
            "17",
            "42",
        ),
        (
            "cfg = {'mode': 'fast', 'retries': 3, 'timeout': 10}\nprint(cfg['mode'])\n# output:",
            "cfg = {'mode': 'safe', 'retries': 3, 'timeout': 10}\nprint(cfg['mode'])\n# output:",
            " ",
            "fast",
            "safe",
        ),
    ]
    use_pairs = pairs[:1] if smoke else pairs
    l_cnt = len(lc.model.layers)
    h_cab = int(lc.model.layers[0].h_cab)
    flip_sum = np.zeros((l_cnt, h_cab, K_CAB), dtype=np.float64)
    leak_ok = True
    valid_pair_cnt = 0

    for ctx_a, ctx_b, q_str, val_a, val_b in use_pairs:
        ids_a = lc.tokenizer.encode(val_a, add_bos=False)
        ids_b = lc.tokenizer.encode(val_b, add_bos=False)
        if not ids_a or not ids_b or ids_a[0] == ids_b[0]:
            continue
        tok_a, tok_b = int(ids_a[0]), int(ids_b[0])

        ctx_a_ids = torch.tensor([lc.tokenizer.encode(ctx_a, add_bos=True)], dtype=torch.long)
        ctx_b_ids = torch.tensor([lc.tokenizer.encode(ctx_b, add_bos=True)], dtype=torch.long)
        q_ids_1 = torch.tensor([lc.tokenizer.encode(q_str, add_bos=False) or [lc.tokenizer.bos_id]], dtype=torch.long)

        st_a = instrumented_encode_prefix(lc.model, ctx_a_ids, TomographyConfig(record_per_token_cabinet=False, compute_organ_logits=False, skip_logits=True))
        st_b = instrumented_encode_prefix(lc.model, ctx_b_ids, TomographyConfig(record_per_token_cabinet=False, compute_organ_logits=False, skip_logits=True))

        # Snapshot Run A state tensors to guarantee zero leakage / zero mutation
        snap_a = [[t.clone() for t in layer_t] for layer_t in st_a["layer_states"]]

        # Intact Run B baseline + batched H_cab * 8 single-booth transplants per layer
        for li in range(l_cnt):
            batched_states: list[dict[str, Any]] = [clone_prefix_state(st_b)]
            coords: list[tuple[int, int]] = []
            for hi in range(h_cab):
                for bi in range(K_CAB):
                    batched_states.append(transplant_booth_into_state(st_a, st_b, li, hi, bi))
                    coords.append((hi, bi))

            # Stack batched states into [1 + H*8, ...]
            b_tot = len(batched_states)
            stacked_layers: list[tuple[torch.Tensor, ...]] = []
            for lj in range(l_cnt):
                n_tup = len(st_b["layer_states"][lj])
                stacked_layers.append(
                    tuple(torch.cat([s["layer_states"][lj][ti] for s in batched_states], dim=0) for ti in range(n_tup))
                )
            batched_init = {
                "conv_ring": torch.cat([s["conv_ring"] for s in batched_states], dim=0),
                "s_rot": torch.cat([s["s_rot"] for s in batched_states], dim=0),
                "layer_states": stacked_layers,
                "h_l1_last": torch.cat([s["h_l1_last"] for s in batched_states], dim=0),
                "h_l0_last": torch.cat([s["h_l0_last"] for s in batched_states], dim=0),
                "h_stem_last": torch.cat([s["h_stem_last"] for s in batched_states], dim=0),
            }
            q_batch = q_ids_1.expand(b_tot, -1)
            q_logits, _ = instrumented_query_from_state(
                lc.model, q_batch, batched_init, TomographyConfig(record_per_token_cabinet=False, compute_organ_logits=False)
            )
            logp_last = F.log_softmax(q_logits[:, -1, :].to(torch.float64), dim=-1)
            diff_ab = (logp_last[:, tok_a] - logp_last[:, tok_b]).cpu().numpy()
            base_diff = float(diff_ab[0])
            for idx_c, (hi, bi) in enumerate(coords):
                flip_sum[li, hi, bi] += float(diff_ab[1 + idx_c] - base_diff)

        for lj, layer_t in enumerate(st_a["layer_states"]):
            for ti, t_cur in enumerate(layer_t):
                if not torch.equal(t_cur, snap_a[lj][ti]):
                    leak_ok = False
        valid_pair_cnt += 1

    if valid_pair_cnt > 0:
        flip_mean = flip_sum / float(valid_pair_cnt)
    else:
        flip_mean = flip_sum

    flat_idx = np.argsort(-flip_mean.ravel())
    top_booths: list[dict[str, Any]] = []
    for fi in flat_idx[:5]:
        li, hi, bi = np.unravel_index(int(fi), flip_mean.shape)
        top_booths.append(
            {
                "layer": int(li),
                "head": int(hi),
                "booth": int(bi),
                "delta_logprob_flip": float(flip_mean[li, hi, bi]),
            }
        )

    return {
        "delta_logprob_flip": flip_mean.tolist(),
        "max_flip": float(np.max(flip_mean)),
        "top_booths": top_booths,
        "booth_localization_gini": _gini(flip_mean),
        "zero_state_leakage": bool(leak_ok),
        "pairs_evaluated": int(valid_pair_cnt),
    }


def build_f3_concept_dataset(lc: LoadedCheckpoint, smoke: bool = False) -> dict[str, Any]:
    """Build sequence-grouped F3 dataset (>=10 distinct sequences, zero cross-seq leakage)."""
    entities = ["Alpha", "Beta", "Gamma", "Delta"]
    vals = ["Paris", "Tokyo", "Berlin", "Cairo"]
    n_seqs = 10 if smoke else 16
    max_seq_f3 = 36 if smoke else 144
    seq_texts: list[str] = []
    seq_meta: list[tuple[int, int, int]] = []
    for si in range(n_seqs):
        ent_idx = si % len(entities)
        val_idx = (si + 1) % len(vals)
        early_fact = f"Rec {entities[ent_idx]}={vals[val_idx]}. "
        mid_facts = "" if smoke else (" ".join(f"Note {k} is {(k + si) % 7}." for k in range(8)) + " ")
        code_blk = (
            "\ndef f(x):\n    y = x + 1\n    if y > 0:\n        y += 1\n    return y\n"
            if smoke
            else "\ndef f(x):\n    y = x + 1\n    if y > 0:\n        for j in range(3):\n            y += j\n    return y\n"
        )
        retained_fact = f"Act {entities[(ent_idx + 1) % 4]}={vals[(val_idx + 1) % 4]}."
        full_txt = early_fact + mid_facts + code_blk + retained_fact
        seq_texts.append(full_txt)
        seq_meta.append((ent_idx, full_txt.find("def f(x):"), len(early_fact) + 8))

    xb_all = _encode_batch(lc.tokenizer, seq_texts, max_len=max_seq_f3)
    _, tr_all = instrumented_forward(
        lc.model,
        xb_all,
        TomographyConfig(mode="intact", record_per_token_cabinet=True, compute_organ_logits=False, skip_logits=True),
    )
    h_l0_all = tr_all["h_l0"].cpu().numpy()
    mu_8_all = tr_all["telemetry"]["mu_8"].permute(0, 2, 1, 3).reshape(n_seqs, xb_all.shape[1], -1).cpu().numpy()
    sig_all = tr_all["telemetry"]["Sigma_8x8"]  # [B, H, T, 8, 8]
    diag_sig_all = torch.diagonal(sig_all, dim1=-2, dim2=-1).permute(0, 2, 1, 3).reshape(n_seqs, xb_all.shape[1], -1).cpu().numpy()

    feat_l0: list[np.ndarray] = []
    feat_mu: list[np.ndarray] = []
    feat_ds: list[np.ndarray] = []
    seq_ids: list[int] = []
    y_ent: list[int] = []
    y_ind: list[int] = []
    y_lag: list[int] = []
    y_evict: list[int] = []

    for si in range(n_seqs):
        ent_idx, code_start, evict_cutoff = seq_meta[si]
        ids = xb_all[si].tolist()
        cum_txt = ""
        for ti, tid in enumerate(ids):
            if tid == lc.tokenizer.pad_id:
                continue
            tok_s = lc.tokenizer.decode([int(tid)], skip_special_tokens=True) if tid > 3 else ""
            cum_txt += tok_s
            pos_ch = len(cum_txt)
            cur_line = cum_txt.rsplit("\n", 1)[-1]
            lead_spaces = len(cur_line) - len(cur_line.lstrip(" "))
            indent_d = min(3, lead_spaces // 4) if pos_ch >= code_start else 0
            lag_b = 0 if ti < 8 else (1 if ti < 24 else (2 if ti < 64 else 3))
            evict_lbl = 1 if pos_ch < evict_cutoff else 0

            feat_l0.append(h_l0_all[si, ti])
            feat_mu.append(mu_8_all[si, ti])
            feat_ds.append(diag_sig_all[si, ti])
            seq_ids.append(si)
            y_ent.append(ent_idx)
            y_ind.append(indent_d)
            y_lag.append(lag_b)
            y_evict.append(evict_lbl)

    return {
        "n_sequences": int(n_seqs),
        "seq_ids": np.array(seq_ids, dtype=np.int64),
        "x_l0": np.stack(feat_l0, axis=0),
        "x_mu": np.stack(feat_mu, axis=0),
        "x_ds": np.stack(feat_ds, axis=0),
        "el_T": tr_all["telemetry"]["el_T"][0:1],
        "concepts": {
            "entity_var_id": (np.array(y_ent, dtype=np.int64), True),
            "syntax_indent_depth": (np.array(y_ind, dtype=np.int64), False),
            "recency_lag_bucket": (np.array(y_lag, dtype=np.int64), True),
            "evicted_vs_retained": (np.array(y_evict, dtype=np.int64), True),
        },
    }


def probe_f3_booth_decoder_and_probes(lc: LoadedCheckpoint, smoke: bool = False) -> dict[str, Any]:
    """F3 (WHAT): Booth Lens Vocabulary Decoder & sequence-grouped 5-fold CV linear concept probes."""
    ds = build_f3_concept_dataset(lc, smoke=smoke)
    booth_lens_tokens = decode_booth_vocabulary(
        lc.model, lc.tokenizer, ds["el_T"], top_k=10
    )

    seq_ids = ds["seq_ids"]
    x_l0 = ds["x_l0"]
    x_mu = ds["x_mu"]
    x_ds = ds["x_ds"]

    probes_out: dict[str, Any] = {}
    all_zero_leak = True
    for c_name, (y_arr, is_cls) in ds["concepts"].items():
        res_l0 = _ridge_cv_5fold(x_l0, y_arr, is_classification=is_cls, group_ids=seq_ids)
        res_mu = _ridge_cv_5fold(x_mu, y_arr, is_classification=is_cls, group_ids=seq_ids)
        res_ds = _ridge_cv_5fold(x_ds, y_arr, is_classification=is_cls, group_ids=seq_ids)
        for r in (res_l0, res_mu, res_ds):
            if not bool(r.get("zero_seq_leakage_verified", False)):
                all_zero_leak = False
        probes_out[c_name] = {
            "L0": res_l0,
            "L1_mu": res_mu,
            "L1_diag_sigma": res_ds,
        }

    return {
        "cv_grouping": "by_sequence_id",
        "zero_seq_leakage_verified": bool(all_zero_leak),
        "n_sequences": int(ds["n_sequences"]),
        "booth_lens_tokens": booth_lens_tokens,
        "linear_concept_probes": probes_out,
    }


def _load_domain_eval_batches(lc: LoadedCheckpoint, n_seqs: int, seq_len: int) -> torch.Tensor:
    """Load real held-out token sequences from val.bin (16k) or multi-domain passages (2k)."""
    if lc.vocab_size >= 16384:
        val_p = DEFAULT_STAGE_E_CORPUS_DIR / "val.bin"
        if val_p.exists():
            mm = np.memmap(val_p, dtype=np.uint16, mode="r")
            stride = max(1, (int(mm.size) - seq_len - 1) // max(1, n_seqs))
            rows = [np.asarray(mm[i * stride : i * stride + seq_len], dtype=np.int64) for i in range(n_seqs)]
            return torch.from_numpy(np.stack(rows, axis=0))
    texts = (
        _load_real_texts("blimp", lc.vocab_size, 2)
        + _load_real_texts("lambada", lc.vocab_size, 2)
        + _load_real_texts("python_code", lc.vocab_size, 2)
    )
    return _encode_batch(lc.tokenizer, texts[:n_seqs], max_len=seq_len)


def probe_f4_spd8_knockout(lc: LoadedCheckpoint, smoke: bool = False) -> dict[str, Any]:
    """F4 (WHAT): SPD8 off-diagonal covariance knockout & eigen-geometry."""
    modes = ["intact", "diag_spd8_only", "iso_spd8", "identity_spd8"]
    n_dom = 2 if smoke else 4
    dom_len = 24 if smoke else 96
    xb_dom = _load_domain_eval_batches(lc, n_dom, dom_len)

    lam_texts = _load_real_texts("lambada", lc.vocab_size, 2 if smoke else 4)
    xb_lam = _encode_batch(lc.tokenizer, lam_texts, max_len=24 if smoke else 96)

    shots_list = [0, 4] if smoke else [0, 2, 4, 8, 16]
    kv_pairs = [
        ("oak", "tree"), ("trout", "fish"), ("granite", "rock"), ("hawk", "bird"),
        ("ruby", "gem"), ("cedar", "wood"), ("salmon", "fish"), ("quartz", "stone"),
        ("linen", "cloth"), ("maple", "tree"), ("copper", "metal"), ("violet", "flower"),
        ("cobalt", "metal"), ("falcon", "bird"), ("marble", "stone"), ("clover", "plant"),
    ]

    mode_metrics: dict[str, Any] = {}
    intact_geom: dict[str, Any] = {}
    all_chol_ok = True

    for mode in modes:
        cfg = TomographyConfig(mode=mode, record_per_token_cabinet=True, compute_organ_logits=False)
        # 1. Domain PPL + SPD8 Cholesky check
        lg_dom, tr_dom = instrumented_forward(lc.model, xb_dom, cfg)
        nll_dom, cnt_dom = _seq_nll_from_logits(lg_dom, xb_dom, lc.tokenizer.pad_id)
        dom_ppl = math.exp(min(30.0, nll_dom / max(1, cnt_dom)))

        # Verify strict Cholesky SPD validity across Sigma_8x8
        sig_all = tr_dom["telemetry"]["Sigma_8x8"].to(torch.float64)  # [B, H, T, 8, 8]
        eigs = torch.linalg.eigvalsh(sig_all)
        min_eig = float(eigs.min().item())
        has_nan = bool(torch.isnan(sig_all).any().item() or torch.isinf(sig_all).any().item())
        try:
            l_chol = torch.linalg.cholesky(sig_all)
            chol_ok = (min_eig > 0.0) and (not has_nan)
            logdet_sig = (2.0 * torch.log(torch.diagonal(l_chol, dim1=-2, dim2=-1)).sum(dim=-1)).mean(dim=1)  # [B, T]
        except RuntimeError:
            chol_ok = False
            logdet_sig = torch.zeros(xb_dom.shape[0], xb_dom.shape[1], dtype=torch.float64)
        if not chol_ok:
            all_chol_ok = False

        if mode == "intact":
            d_diag = torch.diagonal(sig_all, dim1=-2, dim2=-1)
            d_sqrt = torch.sqrt(torch.where(d_diag > 1e-12, d_diag, sig_all.new_full((), 1e-12)))
            corr = sig_all / (d_sqrt.unsqueeze(-1) * d_sqrt.unsqueeze(-2) + 1e-12)
            eye8 = torch.eye(K_STAGES, dtype=torch.float64)
            offdiag_frob = torch.linalg.matrix_norm(corr - eye8, ord="fro")
            cond_nums = eigs[..., -1] / torch.where(eigs[..., 0] > 1e-12, eigs[..., 0], eigs.new_full((), 1e-12))
            intact_geom = {
                "offdiag_corr_mass_frob": float(offdiag_frob.mean().item()),
                "cond_number_median": float(torch.median(cond_nums).item()),
                "min_eigenvalue": min_eig,
            }

        # Abstention AUROC: trace(Sigma) vs logdet(Sigma) predicting next-token error on domain tokens
        _, top1_dom = torch.topk(lg_dom[:, :-1, :], k=1, dim=-1)
        tgt_dom = xb_dom[:, 1:]
        v_dom = (tgt_dom != lc.tokenizer.pad_id).cpu().numpy().ravel()
        err_lbl = (top1_dom.squeeze(-1) != tgt_dom).to(torch.int64).cpu().numpy().ravel()[v_dom]
        tr_sig_tok = tr_dom["telemetry"]["trace_sigma"].mean(dim=1)[:, :-1].cpu().numpy().ravel()[v_dom]
        ld_sig_tok = logdet_sig[:, :-1].cpu().numpy().ravel()[v_dom]
        auroc_trace = _auroc_rank(err_lbl, tr_sig_tok)
        auroc_logdet = _auroc_rank(err_lbl, ld_sig_tok)

        # 2. LAMBADA discourse NLL
        lg_lam, _ = instrumented_forward(
            lc.model, xb_lam, TomographyConfig(mode=mode, record_per_token_cabinet=False, compute_organ_logits=False)
        )
        nll_lam, cnt_lam = _seq_nll_from_logits(lg_lam, xb_lam, lc.tokenizer.pad_id)
        lam_nll = nll_lam / max(1, cnt_lam)

        # 3. 0..16-shot ICL NLL & acc (batched across shots)
        icl_seqs: list[list[int]] = []
        icl_pfxs: list[int] = []
        icl_ans0: list[int] = []
        for k_sh in shots_list:
            ctx_lines = [f"pair: {a} -> {b}" for a, b in kv_pairs[:k_sh]]
            q_a, q_b = kv_pairs[0]
            prompt_s = ("\n".join(ctx_lines) + "\n" if ctx_lines else "") + f"pair: {q_a} ->"
            ans_s = f" {q_b}"
            p_ids = lc.tokenizer.encode(prompt_s, add_bos=True)
            a_ids = lc.tokenizer.encode(ans_s, add_bos=False) or [lc.tokenizer.eos_id]
            icl_seqs.append(p_ids + a_ids)
            icl_pfxs.append(len(p_ids))
            icl_ans0.append(int(a_ids[0]))
        max_icl_l = max(len(s) for s in icl_seqs)
        xb_icl = torch.full((len(icl_seqs), max_icl_l), lc.tokenizer.pad_id, dtype=torch.long)
        for ii, s in enumerate(icl_seqs):
            xb_icl[ii, : len(s)] = torch.tensor(s, dtype=torch.long)
        lg_icl, _ = instrumented_forward(
            lc.model, xb_icl, TomographyConfig(mode=mode, record_per_token_cabinet=False, compute_organ_logits=False)
        )

        icl_by_shot: dict[str, Any] = {}
        for ii, k_sh in enumerate(shots_list):
            slen = len(icl_seqs[ii])
            plen = icl_pfxs[ii]
            nll_i, cnt_i = _seq_nll_from_logits(
                lg_icl[ii : ii + 1, :slen, :], xb_icl[ii : ii + 1, :slen], lc.tokenizer.pad_id, start_pos=plen
            )
            _, top1_i = torch.topk(lg_icl[ii, plen - 1, :], k=1)
            acc_i = 1.0 if int(top1_i[0].item()) == icl_ans0[ii] else 0.0
            icl_by_shot[str(k_sh)] = {"nll": nll_i / max(1, cnt_i), "acc": acc_i}

        mode_metrics[mode] = {
            "domain_ppl": float(dom_ppl),
            "lambada_discourse_nll": float(lam_nll),
            "icl_by_shot": icl_by_shot,
            "abstention_auroc_trace_sigma": float(auroc_trace),
            "abstention_auroc_logdet_sigma": float(auroc_logdet),
            "cholesky_spd_ok": bool(chol_ok),
            "min_eig": float(min_eig),
        }

    return {
        "modes": mode_metrics,
        "intact_geometry": intact_geom,
        "cholesky_spd_ok": bool(all_chol_ok),
    }


def probe_f5_oscilloscope(lc: LoadedCheckpoint, smoke: bool = False) -> dict[str, Any]:
    """F5 (WHEN): Token-level write-gate & Riccati surprisal oscilloscope stratified by token role."""
    segments = [
        ("Record ", "stopword_punct"),
        ("Alice lives in Paris", "entity_def"),
        (". Meanwhile ", "stopword_punct"),
        ("the morning train passes slowly over the bridge", "distractor"),
        (". ", "stopword_punct"),
        ("def compute(x): return x + 1", "python_kw_op"),
        (" # Note: ", "stopword_punct"),
        ("Actually Alice moved to Tokyo", "fact_correction"),
        (".", "stopword_punct"),
    ]
    full_txt = "".join(s for s, _ in segments)
    char_roles: list[str] = []
    for seg_s, role in segments:
        char_roles.extend([role] * len(seg_s))

    ids = lc.tokenizer.encode(full_txt, add_bos=True)
    if smoke:
        ids = ids[:96]
    xb = torch.tensor([ids], dtype=torch.long)
    _, trace = instrumented_forward(
        lc.model, xb, TomographyConfig(mode="intact", record_per_token_cabinet=False, compute_organ_logits=False, skip_logits=True)
    )
    telem = trace["telemetry"]

    wg = telem["write_gate"][0].mean(dim=0).cpu().numpy()
    maha = telem["innovation_mahalanobis_sq"][0].mean(dim=0).cpu().numpy()
    dlog = telem["delta_logdet_lambda"][0].mean(dim=0).cpu().numpy()
    vip = telem["vip_repulsion"][0].mean(dim=0).cpu().numpy()

    roles_list = ["entity_def", "python_kw_op", "fact_correction", "stopword_punct", "distractor"]
    buckets: dict[str, dict[str, list[float]]] = {
        r: {"write_gate": [], "innovation_mahalanobis_sq": [], "delta_logdet_lambda": [], "vip_repulsion": []}
        for r in roles_list
    }

    cum_len = 0
    for ti, tid in enumerate(ids):
        if tid in (lc.tokenizer.pad_id, lc.tokenizer.bos_id, lc.tokenizer.eos_id):
            continue
        piece = lc.tokenizer.decode([int(tid)], skip_special_tokens=True)
        mid_char = min(len(char_roles) - 1, cum_len + max(0, len(piece) // 2))
        role = char_roles[mid_char] if char_roles else "distractor"
        cum_len += len(piece)
        b = buckets[role]
        b["write_gate"].append(float(wg[ti]))
        b["innovation_mahalanobis_sq"].append(float(maha[ti]))
        b["delta_logdet_lambda"].append(float(dlog[ti]))
        b["vip_repulsion"].append(float(vip[ti]))

    stratified: dict[str, Any] = {}
    for r in roles_list:
        b = buckets[r]
        stratified[r] = {
            "count": int(len(b["write_gate"])),
            **{
                k: {
                    "mean": float(np.mean(v)) if v else 0.0,
                    "std_ddof1": _std_ddof1(v),
                    "max": float(np.max(v)) if v else 0.0,
                }
                for k, v in b.items()
            },
        }
    return {"by_role": stratified, "seq_len": int(len(ids))}


def probe_f6_handoff_and_overflow(
    lc: LoadedCheckpoint,
    max_lag: int = 4096,
    smoke: bool = False,
) -> dict[str, Any]:
    """F6 (WHEN): L0 -> L1 temporal handoff curve (up to max_lag) & 8-booth overflow lifecycle (K=1..24)."""
    all_lags = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096]
    if smoke:
        lags = [d for d in [1, 16, 64] if d <= max_lag]
    else:
        lags = [d for d in all_lags if d <= max_lag]
    if not lags:
        lags = [1]

    fact_ids = lc.tokenizer.encode("KeyAlpha is 73. ", add_bos=True)
    filler_unit = lc.tokenizer.encode("The breeze moves across the quiet valley today. ", add_bos=False) or [4, 5, 6]
    query_pfx = lc.tokenizer.encode("Question: KeyAlpha is", add_bos=False)
    ans_ids = lc.tokenizer.encode(" 73", add_bos=False) or [4]
    query_full = query_pfx + ans_ids

    # Build a single reusable filler stream of length lags[-1]
    need_len = int(lags[-1])
    filler_stream: list[int] = []
    while len(filler_stream) < need_len:
        filler_stream.extend(filler_unit)
    filler_stream = filler_stream[:need_len]

    modes = ["intact", "l1_only_l0_wiped", "l0_only"]
    curves: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

    for mode in modes:
        cfg = TomographyConfig(mode=mode, record_per_token_cabinet=False, compute_organ_logits=False)
        cfg_nolog = TomographyConfig(mode=mode, record_per_token_cabinet=False, compute_organ_logits=False, skip_logits=True)
        cur_state = instrumented_encode_prefix(lc.model, torch.tensor([fact_ids], dtype=torch.long), cfg_nolog)
        prev_d = 0
        for d in lags:
            if d > prev_d:
                chunk = torch.tensor([filler_stream[prev_d:d]], dtype=torch.long)
                _, tr_step = instrumented_query_from_state(lc.model, chunk, cur_state, cfg_nolog)
                cur_state = {
                    "conv_ring": tr_step["conv_ring"],
                    "s_rot": tr_step["s_rot"],
                    "layer_states": tr_step["layer_states"],
                    "h_l1_last": tr_step["h_l1"][:, -1, :],
                    "h_l0_last": tr_step["h_l0"][:, -1, :],
                    "h_stem_last": tr_step["h_stem"][:, -1, :],
                }
                prev_d = d

            q_t = torch.tensor([query_full], dtype=torch.long)
            q_logits, _ = instrumented_query_from_state(lc.model, q_t, clone_prefix_state(cur_state), cfg)
            nll_q, cnt_q = _seq_nll_from_logits(
                q_logits, q_t, lc.tokenizer.pad_id, start_pos=len(query_pfx)
            )
            _, top1_q = torch.topk(q_logits[0, len(query_pfx) - 1, :], k=1)
            acc_q = 1.0 if int(top1_q[0].item()) == int(ans_ids[0]) else 0.0
            curves[mode].append({"lag": int(d), "nll": float(nll_q / max(1, cnt_q)), "acc": float(acc_q)})

    # Find handoff horizon d_star where l1_only_l0_wiped outperforms (lower NLL than) l0_only
    d_star: int | None = None
    for pt_l1, pt_l0 in zip(curves["l1_only_l0_wiped"], curves["l0_only"]):
        if pt_l1["nll"] <= pt_l0["nll"]:
            d_star = int(pt_l1["lag"])
            break
    if d_star is None:
        # Lag with minimum NLL gap (l1 - l0)
        gaps = [
            (pt_l1["nll"] - pt_l0["nll"], int(pt_l1["lag"]))
            for pt_l1, pt_l0 in zip(curves["l1_only_l0_wiped"], curves["l0_only"])
        ]
        d_star = min(gaps, key=lambda x: x[0])[1]

    # Part B: 8-booth overflow lifecycle K = 1..24
    k_total = 9 if smoke else 24
    fact_tokens: list[int] = [lc.tokenizer.bos_id]
    fact_end_pos: list[int] = []
    cities = [
        "Paris", "Tokyo", "Berlin", "Cairo", "Lima", "Oslo", "Rome", "Seoul",
        "Prague", "Lisbon", "Vienna", "Dublin", "Madrid", "Athens", "Zurich", "Milan",
        "Boston", "Austin", "Denver", "Seattle", "Ottawa", "Sydney", "Kyoto", "Munich",
    ]
    for k_i in range(k_total):
        seg = f"F{k_i + 1}:{cities[k_i]}. " if smoke else f"Fact{k_i + 1}: E{k_i + 1} is {cities[k_i]}. "
        fact_tokens.extend(lc.tokenizer.encode(seg, add_bos=False))
        fact_end_pos.append(len(fact_tokens) - 1)

    xb_ov = torch.tensor([fact_tokens], dtype=torch.long)
    # Single forward pass recording per-token K_mem_seq, occ_seq, r_write, trace_sigma
    _, tr_ov = instrumented_forward(
        lc.model,
        xb_ov,
        TomographyConfig(mode="intact", record_per_token_cabinet=False, record_k_mem_seq=True, compute_organ_logits=False, skip_logits=True),
    )
    tel_ov = tr_ov["telemetry"]
    occ_seq = tel_ov["occ_seq"][0]       # [H, T, 8]
    tr_sig_seq = tel_ov["trace_sigma"][0]  # [H, T]
    rw_seq = tel_ov["r_write"][0]        # [H, T, 8]
    km_seq = tel_ov["K_mem_seq"][0].to(torch.float64)  # [H, T, 8, 16]
    triu_i, triu_j = np.triu_indices(K_CAB, k=1)

    overflow_trace: list[dict[str, Any]] = []
    eviction_order: list[int] = []
    prev_pos = 0
    for k_i, end_pos in enumerate(fact_end_pos):
        occ_k = occ_seq[:, end_pos, :].mean(dim=0).cpu().numpy()
        tr_sig_k = float(tr_sig_seq[:, end_pos].mean().item())
        r_write_mean = rw_seq[:, prev_pos : end_pos + 1, :].mean(dim=(0, 1)).cpu().numpy()
        dom_booth = int(np.argmax(r_write_mean))
        eviction_order.append(dom_booth)
        prev_pos = end_pos + 1

        k_mem = km_seq[:, end_pos, :, :]  # [H, 8, 16]
        k_nrm = F.normalize(k_mem, p=2, dim=-1, eps=1e-6)
        cos_mat = torch.matmul(k_nrm, k_nrm.transpose(-1, -2)).cpu().numpy()
        cos_vals = np.clip(cos_mat[:, triu_i, triu_j], -1.0 + 1e-7, 1.0 - 1e-7)
        mean_ang_deg = float(np.mean(np.arccos(cos_vals) * (180.0 / math.pi)))

        overflow_trace.append(
            {
                "k": int(k_i + 1),
                "mean_booth_occupancy": float(np.mean(occ_k)),
                "per_booth_occupancy": [float(v) for v in occ_k],
                "mean_pairwise_angle_deg": mean_ang_deg,
                "dominant_booth": dom_booth,
                "trace_sigma": tr_sig_k,
            }
        )

    pre_tr = [x["trace_sigma"] for x in overflow_trace[: min(8, len(overflow_trace))]]
    post_tr = [x["trace_sigma"] for x in overflow_trace[8:]] if len(overflow_trace) > 8 else pre_tr
    overflow_jump = float(np.mean(post_tr) - np.mean(pre_tr))

    return {
        "handoff_curves": curves,
        "handoff_horizon_d_star": int(d_star),
        "overflow_lifecycle": overflow_trace,
        "eviction_order": eviction_order,
        "trace_sigma_overflow_jump": overflow_jump,
    }


def probe_f7_dft_and_wy(lc: LoadedCheckpoint, smoke: bool = False) -> dict[str, Any]:
    """F7 (HOW): DFT-64 frequency band-pass & compact-WY Householder knockout."""
    configs = [
        ("intact", TomographyConfig(mode="intact", record_per_token_cabinet=False)),
        ("bandpass_low", TomographyConfig(mode="bandpass_l0", ablate_band="low", record_per_token_cabinet=False)),
        ("bandpass_mid", TomographyConfig(mode="bandpass_l0", ablate_band="mid", record_per_token_cabinet=False)),
        ("bandpass_high", TomographyConfig(mode="bandpass_l0", ablate_band="high", record_per_token_cabinet=False)),
        ("bypass_wy", TomographyConfig(mode="bypass_wy", bypass_wy=True, record_per_token_cabinet=False)),
    ]
    code_texts = _load_real_texts("python_code", lc.vocab_size, 2 if smoke else 4)
    bigram_texts = _load_real_texts("blimp", lc.vocab_size, 2 if smoke else 4)
    xb_code = _encode_batch(lc.tokenizer, code_texts, max_len=40 if smoke else 96)
    xb_bg = _encode_batch(lc.tokenizer, bigram_texts, max_len=32 if smoke else 64)

    # Long-horizon linear readout dataset: decode planted early token class from h_l0 at horizon lag 32..64
    horizon_texts: list[str] = []
    horizon_labels: list[int] = []
    tags = ["North", "South", "East", "West"]
    n_h = 10 if smoke else 16
    for i in range(n_h):
        lbl = i % 4
        filler = " ".join(["item"] * (20 if smoke else 44))
        horizon_texts.append(f"Dir: {tags[lbl]}. {filler} Query:")
        horizon_labels.append(lbl)
    xb_hor = _encode_batch(lc.tokenizer, horizon_texts, max_len=44 if smoke else 80)

    out_modes: dict[str, Any] = {}
    # Compute intact L1 branch outputs once (L0 and L1 run in parallel on h_stem)
    lg_c_intact, tr_c_intact = instrumented_forward(
        lc.model, xb_code, TomographyConfig(mode="intact", record_per_token_cabinet=False, compute_organ_logits=False)
    )
    lg_b_intact, tr_b_intact = instrumented_forward(
        lc.model, xb_bg, TomographyConfig(mode="intact", record_per_token_cabinet=False, compute_organ_logits=False)
    )
    h_l1_code = tr_c_intact["h_l1"]
    h_l1_bg = tr_b_intact["h_l1"]

    for m_name, cfg in configs:
        if m_name == "intact":
            lg_c, lg_b = lg_c_intact, lg_b_intact
        else:
            cfg_c = TomographyConfig(
                mode=cfg.mode,
                ablate_band=cfg.ablate_band,
                bypass_wy=cfg.bypass_wy,
                record_per_token_cabinet=False,
                cached_h_l1=h_l1_code,
                compute_organ_logits=False,
            )
            cfg_b = TomographyConfig(
                mode=cfg.mode,
                ablate_band=cfg.ablate_band,
                bypass_wy=cfg.bypass_wy,
                record_per_token_cabinet=False,
                cached_h_l1=h_l1_bg,
                compute_organ_logits=False,
            )
            lg_c, _ = instrumented_forward(lc.model, xb_code, cfg_c)
            lg_b, _ = instrumented_forward(lc.model, xb_bg, cfg_b)

        nll_c, cnt_c = _seq_nll_from_logits(lg_c, xb_code, lc.tokenizer.pad_id)
        nll_b, cnt_b = _seq_nll_from_logits(lg_b, xb_bg, lc.tokenizer.pad_id)

        cfg_h = TomographyConfig(
            mode=cfg.mode,
            ablate_band=cfg.ablate_band,
            bypass_wy=cfg.bypass_wy,
            record_per_token_cabinet=False,
            skip_l1=True,
            compute_organ_logits=False,
            skip_logits=True,
        )
        _, tr_h = instrumented_forward(lc.model, xb_hor, cfg_h)
        h_l0_last = tr_h["h_l0"][:, -1, :].cpu().numpy()
        ridge_res = _ridge_cv_5fold(h_l0_last, np.array(horizon_labels, dtype=np.int64), is_classification=True)

        out_modes[m_name] = {
            "code_indent_nll": float(nll_c / max(1, cnt_c)),
            "local_bigram_nll": float(nll_b / max(1, cnt_b)),
            "long_horizon_r2_linear": float(ridge_res["cv_r2"]),
            "long_horizon_acc_linear": float(ridge_res["cv_acc"]),
        }
    return {"modes": out_modes}


def probe_f8_zero_grad_invention_movie(lc: LoadedCheckpoint, smoke: bool = False) -> dict[str, Any]:
    """F8 (HOW): Frame-by-frame zero-grad ICL shot trajectory & 64-turn surgical fact overwrite movie."""
    # Part A: 0 -> 1 -> 2 -> 4 -> 8 -> 16 ICL shot trajectory
    shots = [0, 4] if smoke else [0, 1, 2, 4, 8, 16]
    kv_pairs = [
        ("oak", "tree"), ("trout", "fish"), ("granite", "rock"), ("hawk", "bird"),
        ("ruby", "gem"), ("cedar", "wood"), ("salmon", "fish"), ("quartz", "stone"),
        ("linen", "cloth"), ("maple", "tree"), ("copper", "metal"), ("violet", "flower"),
        ("cobalt", "metal"), ("falcon", "bird"), ("marble", "stone"), ("clover", "plant"),
    ]
    trace_sigma_per_shot: dict[str, float] = {}
    max_eig_per_shot: dict[str, float] = {}
    icl_nll_per_shot: dict[str, float] = {}
    icl_acc_per_shot: dict[str, float] = {}

    for k_sh in shots:
        ctx_lines = [f"pair: {a} -> {b}" for a, b in kv_pairs[:k_sh]]
        q_a, q_b = kv_pairs[0]
        prompt_s = ("\n".join(ctx_lines) + "\n" if ctx_lines else "") + f"pair: {q_a} ->"
        ans_s = f" {q_b}"
        p_ids = lc.tokenizer.encode(prompt_s, add_bos=True)
        a_ids = lc.tokenizer.encode(ans_s, add_bos=False) or [lc.tokenizer.eos_id]
        xb = torch.tensor([p_ids + a_ids], dtype=torch.long)
        lg, tr = instrumented_forward(
            lc.model, xb, TomographyConfig(mode="intact", record_per_token_cabinet=True, compute_organ_logits=False)
        )
        nll_s, cnt_s = _seq_nll_from_logits(lg, xb, lc.tokenizer.pad_id, start_pos=len(p_ids))
        _, top1_s = torch.topk(lg[0, len(p_ids) - 1, :], k=1)
        sig_T = tr["telemetry"]["Sigma_T"][0].to(torch.float64)
        eigs = torch.linalg.eigvalsh(sig_T)

        sk = str(k_sh)
        trace_sigma_per_shot[sk] = float(tr["telemetry"]["trace_sigma"][0, :, len(p_ids) - 1].mean().item())
        max_eig_per_shot[sk] = float(eigs[:, -1].mean().item())
        icl_nll_per_shot[sk] = float(nll_s / max(1, cnt_s))
        icl_acc_per_shot[sk] = 1.0 if int(top1_s[0].item()) == int(a_ids[0]) else 0.0

    # Part B: 64-turn surgical fact overwrite movie (turn 1: X=v1, turns 2..47 distractors, turn 48: X=v2, turns 49..63)
    n_turns = 64
    turn_texts: list[str] = []
    for ti in range(n_turns):
        if ti == 0:
            turn_texts.append("System: Start.")
        elif ti == 1:
            turn_texts.append("Record Alpha: city = Paris.")
        elif ti == 48:
            turn_texts.append("Correction Alpha: city = Tokyo.")
        elif ti == 63:
            turn_texts.append("Query Alpha: city =")
        else:
            turn_texts.append("." if smoke else f"Log {ti}: ok.")

    full_ids: list[int] = [lc.tokenizer.bos_id]
    turn_end_toks: list[int] = []
    turn_start_toks: list[int] = []
    sep_prefix = " " if smoke else "\n"
    for t_str in turn_texts:
        turn_start_toks.append(len(full_ids))
        full_ids.extend(lc.tokenizer.encode(sep_prefix + t_str, add_bos=False))
        turn_end_toks.append(len(full_ids) - 1)

    xb_m = torch.tensor([full_ids], dtype=torch.long)
    lg_m, tr_m = instrumented_forward(
        lc.model, xb_m, TomographyConfig(mode="intact", record_per_token_cabinet=True, compute_organ_logits=False)
    )
    tel = tr_m["telemetry"]
    el_seq = tel["mu_8x8"][0]  # [H, T, 8, 8]
    r_w_seq = tel["r_write"][0]  # [H, T, 8]
    tr_sig_seq = tel["trace_sigma"][0]  # [H, T]

    # Target booth b_star & head h_star at turn 1 (X = v1)
    t1_s, t1_e = turn_start_toks[1], turn_end_toks[1]
    rw_t1 = r_w_seq[:, t1_s : t1_e + 1, :].mean(dim=1)  # [H, 8]
    best_flat = int(torch.topk(rw_t1.reshape(-1), k=1).indices[0].item())
    h_star = best_flat // K_CAB
    b_star = best_flat % K_CAB

    # Compute per-turn rewrite norms for target booth vs collateral drift on the other 7 booths
    el_h = el_seq[h_star].cpu().numpy()  # [T, 8, 8]
    turn_frames: list[dict[str, Any]] = []
    for ti in range(n_turns):
        t_cur = turn_end_toks[ti]
        t_prev = turn_end_toks[ti - 1] if ti > 0 else 0
        diff_booths = np.linalg.norm(el_h[t_cur] - el_h[t_prev], axis=-1)  # [8]
        target_norm = float(diff_booths[b_star])
        other_mask = np.ones(K_CAB, dtype=bool)
        other_mask[b_star] = False
        collateral = float(np.mean(diff_booths[other_mask]))
        turn_frames.append(
            {
                "turn": int(ti),
                "target_booth_rewrite_norm": target_norm,
                "collateral_booth_drift": collateral,
                "trace_sigma": float(tr_sig_seq[h_star, t_cur].item()),
            }
        )

    ov_frame = turn_frames[48]
    target_rw_48 = float(ov_frame["target_booth_rewrite_norm"])
    collat_48 = float(ov_frame["collateral_booth_drift"])

    probs_end = F.softmax(lg_m[0, -1, :].to(torch.float64), dim=-1)
    id_v1 = (lc.tokenizer.encode(" Paris", add_bos=False) or [lc.tokenizer.eos_id])[0]
    id_v2 = (lc.tokenizer.encode(" Tokyo", add_bos=False) or [lc.tokenizer.eos_id])[0]
    p_v1 = float(probs_end[id_v1].item())
    p_v2 = float(probs_end[id_v2].item())

    return {
        "icl_shot_trajectory": {
            "shots": shots,
            "trace_sigma_per_shot": trace_sigma_per_shot,
            "max_eig_per_shot": max_eig_per_shot,
            "icl_nll_per_shot": icl_nll_per_shot,
            "icl_acc_per_shot": icl_acc_per_shot,
        },
        "surgical_overwrite_64": {
            "target_head": int(h_star),
            "target_booth": int(b_star),
            "overwrite_turn": 48,
            "target_booth_rewrite_norm": target_rw_48,
            "collateral_booth_drift": collat_48,
            "rewrite_selectivity_ratio": float(target_rw_48 / (collat_48 + 1e-8)),
            "post_overwrite_v1_prob": p_v1,
            "post_overwrite_v2_prob": p_v2,
            "overwrite_v2_gt_v1": bool(p_v2 >= p_v1),
            "frames": turn_frames if not smoke else [turn_frames[1], turn_frames[24], turn_frames[48], turn_frames[63]],
        },
    }


def run_all_probes_f1_f8(
    lc: LoadedCheckpoint,
    *,
    max_lag: int = 4096,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run all 8 white-box probes (F1..F8) on a loaded IMM-PureLM checkpoint."""
    return {
        "f1": probe_f1_logit_lens(lc, smoke=smoke),
        "f2": probe_f2_booth_transplant(lc, smoke=smoke),
        "f3": probe_f3_booth_decoder_and_probes(lc, smoke=smoke),
        "f4": probe_f4_spd8_knockout(lc, smoke=smoke),
        "f5": probe_f5_oscilloscope(lc, smoke=smoke),
        "f6": probe_f6_handoff_and_overflow(lc, max_lag=max_lag, smoke=smoke),
        "f7": probe_f7_dft_and_wy(lc, smoke=smoke),
        "f8": probe_f8_zero_grad_invention_movie(lc, smoke=smoke),
    }
