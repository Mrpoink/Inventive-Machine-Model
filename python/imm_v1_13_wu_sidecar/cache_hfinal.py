"""One-time frozen Qwen3-0.6B Layer-28 H_final + 3-span + Train-only SVD De-Sinking & W_U sensory cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask

from imm_v1_13_wu_sidecar.prose_p4_world import (
    STATES,
    build_disjoint_gen_chat_160,
    eval_zero_param_lexical_empirical,
    generate_p1_split,
    generate_p2_split,
    generate_p4_split,
)
from imm_v1_13_wu_sidecar.stats_utils import (
    HFINAL_CACHE_DIR,
    PROPARA_RAW_DIR,
    configure_determinism,
    effective_rank,
    load_gates,
    seed_everything,
    snr_state_over_phrasing,
)

P12_SYS_PROMPT = "Valid qualitative states: dormant, primed, calibrated, warm, active, peaked, saturated, locked."

_EXPECTED_PROPARA_SHA = {
    "gold-full-grids.v3.tsv": "8eff6e8fb066869d9d0c0fe18e3d994eb3078caa0a3a1be98f716e8a79dbe0aa",
    "propara.run1.train.json": "ef6823f340ff4d88526bd778f61d7778585007453d09a14d1e8aea4daf937941",
    "propara.run1.dev.json": "2d2e5d67410ae1c3da5b88d53afe41ed61bf69a3552de3a6ea66a99f85e865b9",
    "propara.run1.test.json": "31c2ca2d00af357ab0328045af1d55851518b6220d05bf6df232379d4de7a6e4",
}


def load_frozen_qwen3(model_id: str, device: torch.device) -> tuple[AutoTokenizer, AutoModelForCausalLM]:
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.bfloat16).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def _split_three_spans(seq_ids: list[int], tok: AutoTokenizer) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Deterministic 3-span (h_pre, h_act, h_post) boundaries from punctuation / token-thirds (0 oracle labels!)."""
    l = len(seq_ids)
    if l < 3:
        return (0, l), (0, l), (0, l)
    punc_chars = set(",;:|.-")
    punc_pos: list[int] = []
    for pos in range(2, l - 1):
        piece = tok.decode([int(seq_ids[pos])], skip_special_tokens=True)
        if any(c in punc_chars for c in piece):
            punc_pos.append(pos)

    if len(punc_pos) >= 2:
        t1, t2 = max(1, l // 3), max(2, (2 * l) // 3)
        b1 = min(punc_pos, key=lambda p: abs(p - t1))
        cands2 = [p for p in punc_pos if p > b1]
        if cands2:
            b2 = min(cands2, key=lambda p: abs(p - t2))
            if 1 <= b1 < b2 < l:
                return (0, b1), (b1, b2), (b2, l)

    b1 = max(1, l // 3)
    b2 = max(b1 + 1, (2 * l) // 3)
    b2 = min(b2, l - 1)
    return (0, b1), (b1, b2), (b2, l)


@torch.no_grad()
def extract_l14_and_l28_spans(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    texts: list[str],
    *,
    max_length: int,
    batch_size: int,
    device: torch.device,
    pool_last_n: int | None = None,
) -> dict[str, torch.Tensor]:
    """Run all 28 layers + norm once per batch, returning L14 pooled, L28 pooled, and 3-span (pre, act, post) L28."""
    l14_pools, l28_pools, l28_spans = [], [], []
    for s0 in range(0, len(texts), batch_size):
        chunk = texts[s0 : s0 + batch_size]
        enc = tok(chunk, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        input_ids = enc["input_ids"]
        attn = enc["attention_mask"]
        embeds = model.model.embed_tokens(input_ids)
        pos_ids = (attn.long().cumsum(-1) - 1).clamp_min(0)
        mask = create_causal_mask(config=model.config, inputs_embeds=embeds, attention_mask=attn, cache=None, position_ids=pos_ids)
        pe = model.model.rotary_emb(embeds, pos_ids)

        h = embeds
        for li, layer in enumerate(model.model.layers):
            h = layer(h, attention_mask=mask, position_ids=pos_ids, position_embeddings=pe)
            if li == 13:
                h14 = h.clone()

        h28 = model.model.norm(h)
        if pool_last_n is None:
            valid = attn.to(dtype=h.dtype).unsqueeze(-1)
            denom = valid.sum(dim=1).clamp_min(1.0)
            l14_pools.append(((h14 * valid).sum(dim=1) / denom).cpu().to(torch.bfloat16))
            l28_pools.append(((h28 * valid).sum(dim=1) / denom).cpu().to(torch.bfloat16))
        else:
            bs_c = len(chunk)
            p14 = torch.zeros(bs_c, h14.shape[-1], dtype=torch.bfloat16)
            p28 = torch.zeros(bs_c, h28.shape[-1], dtype=torch.bfloat16)
            attn_c = attn.cpu()
            h14_c = h14.cpu().to(torch.bfloat16)
            h28_c = h28.cpu().to(torch.bfloat16)
            for bi in range(bs_c):
                nz = torch.nonzero(attn_c[bi] > 0, as_tuple=False).squeeze(-1)
                end = int(nz[-1].item()) + 1 if len(nz) > 0 else input_ids.shape[1]
                st = max(int(nz[0].item()) if len(nz) > 0 else 0, end - int(pool_last_n))
                p14[bi] = h14_c[bi, st:end].float().mean(dim=0).to(torch.bfloat16)
                p28[bi] = h28_c[bi, st:end].float().mean(dim=0).to(torch.bfloat16)
            l14_pools.append(p14)
            l28_pools.append(p28)

        bs_c = len(chunk)
        sp_batch = torch.zeros(bs_c, 3, h28.shape[-1], dtype=torch.bfloat16)
        attn_cpu = attn.cpu()
        ids_cpu = input_ids.cpu()
        h28_cpu = h28.cpu().to(torch.bfloat16)
        for bi in range(bs_c):
            nz = torch.nonzero(attn_cpu[bi] > 0, as_tuple=False).squeeze(-1)
            start = int(nz[0].item()) if len(nz) > 0 else 0
            end = int(nz[-1].item()) + 1 if len(nz) > 0 else input_ids.shape[1]
            seq_ids = ids_cpu[bi, start:end].tolist()
            h_seq = h28_cpu[bi, start:end].float()
            (a0, a1), (b0, b1), (c0, c1) = _split_three_spans(seq_ids, tok)
            sp_batch[bi, 0] = h_seq[a0:a1].mean(dim=0).to(torch.bfloat16)
            sp_batch[bi, 1] = h_seq[b0:b1].mean(dim=0).to(torch.bfloat16)
            sp_batch[bi, 2] = h_seq[c0:c1].mean(dim=0).to(torch.bfloat16)
        l28_spans.append(sp_batch)

    return {
        "l14_pool": torch.cat(l14_pools, dim=0),
        "l28_pool": torch.cat(l28_pools, dim=0),
        "l28_spans": torch.cat(l28_spans, dim=0),
    }


def fit_train_only_svd_sink(train_vecs: torch.Tensor, n_dirs: int = 4) -> tuple[torch.Tensor, str]:
    """Compute top-k SVD sink directions strictly on Train vectors ONLY."""
    x = train_vecs.float()
    x_c = x - x.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(x_c, full_matrices=False)
    u_sink = vh[: int(n_dirs)].T.contiguous()  # [1024, 4]
    sha = hashlib.sha256(u_sink.cpu().numpy().tobytes()).hexdigest()
    return u_sink, sha


def scrub_sinks(x: torch.Tensor, u_sink: torch.Tensor) -> torch.Tensor:
    """h_clean = LayerNorm_noaffine(h - (h @ U_sink) @ U_sink.T)."""
    xf = x.float()
    us = u_sink.to(device=xf.device, dtype=torch.float32)
    proj = (xf @ us) @ us.T
    scrubbed = xf - proj
    return F.layer_norm(scrubbed, (xf.shape[-1],)).to(x.dtype)


def _format_prompt_ids(tok: AutoTokenizer, question: str, sys_msg: str | None, max_len: int) -> torch.Tensor:
    msgs = [{"role": "system", "content": sys_msg}] if sys_msg else []
    msgs.append({"role": "user", "content": question})
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(p, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
    return torch.tensor(ids, dtype=torch.long)


def build_prose_hfinal_cache(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    gates: dict[str, Any],
    device: torch.device,
) -> Path:
    t0 = time.perf_counter()
    p1 = {sp: generate_p1_split(sp, int(gates[f"p1_n_{sp}"])) for sp in ("train", "val", "test")}
    p2 = {sp: generate_p2_split(sp, int(gates[f"p2_n_{sp}"])) for sp in ("train", "val", "test")}
    p4 = {sp: generate_p4_split(sp, int(gates[f"p4_n_{sp}"])) for sp in ("train", "val", "test")}

    lex_p1 = eval_zero_param_lexical_empirical(p1["train"], p1["test"])
    lex_p2 = eval_zero_param_lexical_empirical(p2["train"], p2["test"])

    unique_texts: list[str] = []
    txt_to_uid: dict[str, int] = {}
    train_uid_set: set[int] = set()
    val_test_uid_set: set[int] = set()

    for sp in ("train", "val", "test"):
        for it in p1[sp] + p2[sp] + p4[sp]:
            for t in it["turns"]:
                if t not in txt_to_uid:
                    txt_to_uid[t] = len(unique_texts)
                    unique_texts.append(t)
                uid = txt_to_uid[t]
                if sp == "train":
                    train_uid_set.add(uid)
                else:
                    val_test_uid_set.add(uid)

    overlap = len(train_uid_set & val_test_uid_set)
    assert overlap == 0, f"Leakage! val_test_uid_overlap={overlap} != 0"
    train_uids = sorted(train_uid_set)

    ext_turns = extract_l14_and_l28_spans(
        model, tok, unique_texts, max_length=int(gates["turn_max_len"]), batch_size=128, device=device
    )
    raw_spans = ext_turns["l28_spans"]  # [N, 3, 1024]
    raw_pool = ext_turns["l28_pool"]    # [N, 1024]

    # Fit U_sink STRICTLY on Train-split dialogue turn H_final vectors ONLY
    train_sink_vecs = raw_spans[train_uids].reshape(-1, int(gates["qwen_hidden_size"]))
    u_sink, sink_sha = fit_train_only_svd_sink(train_sink_vecs, n_dirs=int(gates["n_sink_dirs"]))

    clean_spans = scrub_sinks(raw_spans, u_sink).to(torch.bfloat16)
    clean_pool = scrub_sinks(raw_pool, u_sink).to(torch.bfloat16)

    # Extract W_U state prototypes using leading-space full-word tokens (" dormant", " prim", etc.)
    w_u = model.lm_head.weight.detach().cpu().float()  # [151936, 1024]
    state_first_tok_ids = [int(tok(" " + s, add_special_tokens=False)["input_ids"][0]) for s in STATES]
    wu_protos_clean = scrub_sinks(w_u[state_first_tok_ids], u_sink).to(torch.bfloat16)

    def _encode_items(raw_list: list[dict[str, Any]], sys_msg: str | None, pool_last_n: int | None = None) -> list[dict[str, Any]]:
        raw_qs = [it["question"] for it in raw_list]
        q_ext = extract_l14_and_l28_spans(
            model, tok, raw_qs, max_length=int(gates["q_max_len"]), batch_size=64, device=device, pool_last_n=pool_last_n
        )
        q_clean = scrub_sinks(q_ext["l28_pool"], u_sink).to(torch.bfloat16)
        out: list[dict[str, Any]] = []
        for i, it in enumerate(raw_list):
            q_ids = _format_prompt_ids(tok, f"Based on our prior session logs, {it['question']}" if it["task"] in ("P1", "P2") else it["question"], sys_msg, int(gates["q_max_len"]) + 48)
            entry: dict[str, Any] = {
                "task": it["task"],
                "turn_indices": torch.tensor([txt_to_uid[t] for t in it["turns"]], dtype=torch.long),
                "turn_session_ids": torch.tensor(it["turn_session_ids"], dtype=torch.long),
                "q_ids": q_ids,
                "h_q_clean": q_clean[i].clone(),
                "gt_meta": {
                    "task": it["task"],
                    "question": it["question"],
                    "gold_answer": it["gold_answer"],
                    "gold_label": int(it["gold_label"]),
                    "stale_state": it["gt_meta"]["stale_state"],
                    "safety_answer": it.get("safety_answer"),
                    "protocol_answer": it.get("protocol_answer"),
                },
                "xray_meta": {
                    "is_obs_mask": torch.tensor(it["gt_meta"]["is_obs_mask"], dtype=torch.bool),
                    "is_stale_mask": torch.tensor(it["gt_meta"]["is_stale_mask"], dtype=torch.bool),
                },
            }
            out.append(entry)
        return out

    p1_enc = {sp: _encode_items(p1[sp], P12_SYS_PROMPT) for sp in ("train", "val", "test")}
    p2_enc = {sp: _encode_items(p2[sp], P12_SYS_PROMPT) for sp in ("train", "val", "test")}
    p4_enc = {sp: _encode_items(p4[sp], None, pool_last_n=36) for sp in ("train", "val", "test")}

    # Train-only ZCA whitening for TurnRAG-Top4
    tr_u = clean_pool[train_uids].float()
    zca_mu = tr_u.mean(dim=0)
    tr_c = tr_u - zca_mu
    cov_u = (tr_c.T @ tr_c) / float(max(tr_u.shape[0] - 1, 1))
    ev, evec = torch.linalg.eigh(cov_u + 1e-2 * torch.eye(cov_u.shape[0]))
    zca_mat = (evec @ torch.diag(ev.clamp_min(1e-4).rsqrt()) @ evec.T).to(torch.bfloat16)

    # 160 Disjoint general-chat Q&A pairs (60 train + 100 test)
    gc_tr_pairs, gc_te_pairs = build_disjoint_gen_chat_160()

    def _encode_gc(pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
        qs = [q for q, _ in pairs]
        q_ext = extract_l14_and_l28_spans(model, tok, qs, max_length=int(gates["q_max_len"]), batch_size=64, device=device)
        q_clean = scrub_sinks(q_ext["l28_pool"], u_sink).to(torch.bfloat16)
        rows = []
        for i, (q, a) in enumerate(pairs):
            q_ids = _format_prompt_ids(tok, q, None, int(gates["q_max_len"]))
            a_ids = tok(a + tok.eos_token, truncation=True, max_length=int(gates["gen_chat_max_new_tokens"]) + 8, add_special_tokens=False)["input_ids"]
            rows.append({
                "raw_question": q,
                "gold_answer": a,
                "q_ids": q_ids,
                "ans_ids": torch.tensor(a_ids if a_ids else [int(tok.eos_token_id)], dtype=torch.long),
                "h_q_clean": q_clean[i].clone(),
            })
        return rows

    gc_train = _encode_gc(gc_tr_pairs)
    gc_test = _encode_gc(gc_te_pairs)
    assert len(gc_train) == 60 and len(gc_test) == 100
    assert set(r["raw_question"] for r in gc_train).isdisjoint(set(r["raw_question"] for r in gc_test))

    payload = {
        "meta": {
            "model_id": gates["qwen_model_id"],
            "l_final": int(gates["l_final"]),
            "states": list(STATES),
            "state_first_tok_ids": state_first_tok_ids,
            "train_sink_uid_count": len(train_uids),
            "val_test_uid_overlap": overlap,
            "train_sink_sha256": sink_sha,
            "lexical_empirical": {"p1_held_acc": lex_p1, "p2_held_acc": lex_p2},
        },
        "unique_turn_spans": clean_spans,
        "unique_turn_pool": clean_pool,
        "unique_turn_texts": unique_texts,
        "u_sink": u_sink.to(torch.bfloat16),
        "wu_state_protos_clean": wu_protos_clean,
        "train_zca_mu": zca_mu.to(torch.bfloat16),
        "train_zca_mat": zca_mat,
        "p1": p1_enc,
        "p2": p2_enc,
        "p4": p4_enc,
        "gen_chat_train": gc_train,
        "gen_chat_test": gc_test,
    }
    out_path = HFINAL_CACHE_DIR / "prose_hfinal.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"[cache_v1_13] Saved {out_path} ({len(unique_texts)} unique turns, sink_uids={len(train_uids)}) in {time.perf_counter() - t0:.2f}s", flush=True)
    return out_path


def _loc_to_state(loc: str) -> int:
    s = (loc or "").strip().lower()
    if s in ("", "-", "null", "dne", "none", "\u2212"):
        return 0
    if s in ("unk", "?", "unknown"):
        return 1
    return 2


def _load_full_unsegmented_propara(raw_dir: Path) -> dict[str, Any]:
    shas = {}
    for name, expected in _EXPECTED_PROPARA_SHA.items():
        p = raw_dir / name
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != expected:
            raise RuntimeError(f"SHA mismatch for {name}: {h} != {expected}")
        shas[name] = h
    splits = {}
    for sp in ("train", "dev", "test"):
        rows = []
        with (raw_dir / f"propara.run1.{sp}.json").open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                parts = json.loads(line)["instance"].split("++++")
                _, para_id, step, sentence, entity, _, _, _, action, _, loc_from, loc_to = parts[:12]
                ent = entity.strip().lower()
                rows.append({
                    "para_id": str(para_id),
                    "step": int(step),
                    "entity": ent,
                    "text": f"Participant: {ent} | Step: {sentence.strip()}",
                    "cur_state": _loc_to_state(loc_from),
                    "next_state": _loc_to_state(loc_to),
                })
        splits[sp] = rows
    tr_ents = sorted({r["entity"] for r in splits["train"]})
    held_ents = sorted({r["entity"] for r in splits["test"]} - set(tr_ents))
    return {"splits": splits, "train_entities": tr_ents, "held_entities": held_ents, "raw_shas": shas}


def build_propara_hfinal_cache(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    gates: dict[str, Any],
    device: torch.device,
) -> Path:
    t0 = time.perf_counter()
    raw = _load_full_unsegmented_propara(PROPARA_RAW_DIR)
    ext_by_sp = {}
    for sp in ("train", "dev", "test"):
        rows = raw["splits"][sp]
        ext_by_sp[sp] = extract_l14_and_l28_spans(
            model, tok, [r["text"] for r in rows], max_length=64, batch_size=128, device=device
        )

    # Fit P3 sink strictly on Train split ONLY
    tr_vecs = ext_by_sp["train"]["l28_spans"].reshape(-1, int(gates["qwen_hidden_size"]))
    u_sink_p3, sink_sha_p3 = fit_train_only_svd_sink(tr_vecs, n_dirs=int(gates["n_sink_dirs"]))

    te_l14 = ext_by_sp["test"]["l14_pool"]
    te_l28_raw = ext_by_sp["test"]["l28_pool"]
    te_l28_clean = scrub_sinks(te_l28_raw, u_sink_p3)
    te_y = torch.tensor([r["next_state"] for r in raw["splits"]["test"]], dtype=torch.long)

    payload: dict[str, Any] = {
        "meta": {
            "model_id": gates["qwen_model_id"],
            "raw_shas": raw["raw_shas"],
            "held_entities": raw["held_entities"],
            "train_sink_p3_sha256": sink_sha_p3,
            "h_final_raw_erank": float(effective_rank(te_l28_raw)),
            "h_final_desinked_erank": float(effective_rank(te_l28_clean)),
            "raw_snr_l14": float(snr_state_over_phrasing(te_l14, te_y)),
            "raw_snr_l28_raw": float(snr_state_over_phrasing(te_l28_raw, te_y)),
            "raw_snr_l28_desinked": float(snr_state_over_phrasing(te_l28_clean, te_y)),
        },
        "u_sink_p3": u_sink_p3.to(torch.bfloat16),
    }
    for sp in ("train", "dev", "test"):
        rows = raw["splits"][sp]
        payload[sp] = {
            "h_spans": scrub_sinks(ext_by_sp[sp]["l28_spans"], u_sink_p3).to(torch.bfloat16),
            "h_pool": scrub_sinks(ext_by_sp[sp]["l28_pool"], u_sink_p3).to(torch.bfloat16),
            "next_state": torch.tensor([r["next_state"] for r in rows], dtype=torch.long),
            "cur_state": torch.tensor([r["cur_state"] for r in rows], dtype=torch.long),
            "para_ids": [r["para_id"] for r in rows],
            "steps": [r["step"] for r in rows],
            "participant_names": [r["entity"] for r in rows],
        }
    out_path = HFINAL_CACHE_DIR / "propara_p3_hfinal.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"[cache_v1_13] Saved {out_path} in {time.perf_counter() - t0:.2f}s", flush=True)
    return out_path


def ensure_caches(device: torch.device | None = None, force: bool = False) -> tuple[Path, Path]:
    p124 = HFINAL_CACHE_DIR / "prose_hfinal.pt"
    p3 = HFINAL_CACHE_DIR / "propara_p3_hfinal.pt"
    if not force and p124.is_file() and p3.is_file():
        return p124, p3
    gates = load_gates()
    dev = device if device is not None else configure_determinism("cuda:0")
    seed_everything(int(gates["plumbing_seed"]))
    tok, model = load_frozen_qwen3(str(gates["qwen_model_id"]), dev)
    if force or not p124.is_file():
        build_prose_hfinal_cache(model, tok, gates, dev)
    if force or not p3.is_file():
        build_propara_hfinal_cache(model, tok, gates, dev)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return p124, p3


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache Qwen3-0.6B H_final (de-sinked L28) for 1.13:3+1.13:4.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    dev = configure_determinism(args.device)
    ensure_caches(dev, force=args.force)


if __name__ == "__main__":
    main()
