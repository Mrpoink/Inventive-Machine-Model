"""One-time frozen Qwen3-0.6B L_split=14 H_mid caching for v1.11:2 (Tasks P1, P2, P3 & Gen-Chat)."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask

from imm_v1_11_2_prose_invention.prose_world import (
    STATES,
    build_disjoint_gen_chat,
    eval_zero_param_lexical_empirical,
    generate_p1_split,
    generate_p2_split,
)
from imm_v1_11_2_prose_invention.stats_utils import (
    HMID_CACHE_DIR,
    PROPARA_RAW_DIR,
    configure_determinism,
    load_gates,
    seed_everything,
)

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
    model = AutoModelForCausalLM.from_pretrained(
        model_id, local_files_only=True, dtype=torch.bfloat16
    ).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


@torch.no_grad()
def extract_hmid_pooled(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    texts: list[str],
    *,
    l_split: int,
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    outs: list[torch.Tensor] = []
    for s0 in range(0, len(texts), batch_size):
        chunk = texts[s0 : s0 + batch_size]
        enc = tok(chunk, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        input_ids = enc["input_ids"]
        attn = enc["attention_mask"]
        embeds = model.model.embed_tokens(input_ids)
        pos_ids = (attn.long().cumsum(-1) - 1).clamp_min(0)
        mask = create_causal_mask(
            config=model.config, inputs_embeds=embeds, attention_mask=attn, cache=None, position_ids=pos_ids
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
def extract_token_hmid(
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
    rows: list[dict[str, Any]] = []
    for i, p in enumerate(prompts):
        q_ids = tok(p, truncation=True, max_length=q_max_len, add_special_tokens=False)["input_ids"]
        if answers is not None:
            a_ids = tok(answers[i] + tok.eos_token, truncation=True, max_length=ans_max_len, add_special_tokens=False)["input_ids"]
            if not a_ids:
                a_ids = [int(tok.eos_token_id)]
        else:
            a_ids = []
        rows.append({"q_ids": q_ids, "ans_ids": a_ids})

    pad_id = int(tok.pad_token_id)
    for s0 in range(0, len(rows), batch_size):
        chunk = rows[s0 : s0 + batch_size]
        seqs = [r["q_ids"] + r["ans_ids"] for r in chunk]
        max_l = max(len(s) for s in seqs)
        ids_t = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device=device)
        attn_t = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            ids_t[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_t[bi, : len(s)] = 1
        embeds = model.model.embed_tokens(ids_t)
        pos_ids = torch.arange(max_l, device=device).unsqueeze(0).expand(len(chunk), -1)
        mask = create_causal_mask(
            config=model.config, inputs_embeds=embeds, attention_mask=attn_t, cache=None, position_ids=pos_ids
        )
        pe = model.model.rotary_emb(embeds, pos_ids)
        h = embeds
        for layer in model.model.layers[:l_split]:
            h = layer(h, attention_mask=mask, position_ids=pos_ids, position_embeddings=pe)
        h_cpu = h.cpu().to(torch.bfloat16)

        for bi, r in enumerate(chunk):
            lq = len(r["q_ids"])
            la = len(r["ans_ids"])
            r["q_ids_t"] = torch.tensor(r["q_ids"], dtype=torch.long)
            r["h_q_mid"] = h_cpu[bi, :lq].clone()
            if la > 0:
                r["ans_ids_t"] = torch.tensor(r["ans_ids"], dtype=torch.long)
                r["h_ans_mid"] = h_cpu[bi, lq : lq + la].clone()
            del r["q_ids"]
            del r["ans_ids"]
    return rows


def build_prose_cache(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    gates: dict[str, Any],
    device: torch.device,
) -> Path:
    t0 = time.perf_counter()
    l_split = int(gates["l_split"])

    p1 = {
        "train": generate_p1_split("train", int(gates["p1_n_train"])),
        "val": generate_p1_split("val", int(gates["p1_n_val"])),
        "test": generate_p1_split("test", int(gates["p1_n_test"])),
    }
    p2 = {
        "train": generate_p2_split("train", int(gates["p2_n_train"])),
        "val": generate_p2_split("val", int(gates["p2_n_val"])),
        "test": generate_p2_split("test", int(gates["p2_n_test"])),
    }

    lex_p1 = eval_zero_param_lexical_empirical(p1["train"], p1["test"])
    lex_p2 = eval_zero_param_lexical_empirical(p2["train"], p2["test"])

    unique_texts: list[str] = []
    txt_to_uid: dict[str, int] = {}
    for sp in ("train", "val", "test"):
        for it in p1[sp] + p2[sp]:
            for t in it["turns"]:
                if t not in txt_to_uid:
                    txt_to_uid[t] = len(unique_texts)
                    unique_texts.append(t)

    unique_turn_hmid = extract_hmid_pooled(
        model,
        tok,
        unique_texts,
        l_split=l_split,
        max_length=int(gates["turn_max_len"]),
        batch_size=128,
        device=device,
    )

    def _encode_items(raw_list: list[dict[str, Any]], include_ans: bool) -> list[dict[str, Any]]:
        raw_qs = [it["question"] for it in raw_list]
        q_raw_pool = extract_hmid_pooled(
            model, tok, raw_qs, l_split=l_split, max_length=int(gates["q_max_len"]), batch_size=64, device=device
        )
        prompts = [
            tok.apply_chat_template(
                [{"role": "user", "content": f"Based on our prior session logs, {it['question']}"}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for it in raw_list
        ]
        answers = [it["gold_answer"] for it in raw_list] if include_ans else None
        toks = extract_token_hmid(
            model,
            prompts,
            answers,
            tok,
            l_split=l_split,
            q_max_len=int(gates["q_max_len"]),
            ans_max_len=int(gates["ans_max_len"]),
            batch_size=32,
            device=device,
        )
        out: list[dict[str, Any]] = []
        for i, it in enumerate(raw_list):
            t_uids = torch.tensor([txt_to_uid[t] for t in it["turns"]], dtype=torch.long)
            entry: dict[str, Any] = {
                "task": it["task"],
                "turn_indices": t_uids,
                "turn_session_ids": torch.tensor(it["turn_session_ids"], dtype=torch.long),
                "q_ids": toks[i]["q_ids_t"],
                "h_q_mid": toks[i]["h_q_mid"],
                "h_q_pool": q_raw_pool[i].clone(),
                "gt_meta": {
                    "task": it["task"],
                    "question": it["question"],
                    "gold_answer": it["gold_answer"],
                    "gold_label": int(it["gold_label"]),
                    "stale_state": it["gt_meta"]["stale_state"],
                },
                "xray_meta": {
                    "is_obs_mask": torch.tensor(it["gt_meta"]["is_obs_mask"], dtype=torch.bool),
                    "is_stale_mask": torch.tensor(it["gt_meta"]["is_stale_mask"], dtype=torch.bool),
                },
            }
            if include_ans:
                entry["ans_ids"] = toks[i]["ans_ids_t"]
                entry["h_ans_mid"] = toks[i]["h_ans_mid"]
            out.append(entry)
        return out

    p1_enc = {sp: _encode_items(p1[sp], include_ans=(sp in ("train", "val"))) for sp in ("train", "val", "test")}
    p2_enc = {sp: _encode_items(p2[sp], include_ans=(sp in ("train", "val"))) for sp in ("train", "val", "test")}

    # Train-only ZCA whitening operator for 0-param TurnRAG-Top4
    tr_uids = torch.cat([it["turn_indices"] for it in p1_enc["train"] + p2_enc["train"]]).unique()
    tr_u = unique_turn_hmid[tr_uids].float()
    zca_mu = tr_u.mean(dim=0)
    tr_c = tr_u - zca_mu
    cov_u = (tr_c.T @ tr_c) / float(max(tr_u.shape[0] - 1, 1))
    evals_u, evecs_u = torch.linalg.eigh(cov_u + 1e-2 * torch.eye(cov_u.shape[0]))
    zca_mat = (evecs_u @ torch.diag(evals_u.clamp_min(1e-4).rsqrt()) @ evecs_u.T).to(torch.bfloat16)

    # Disjoint general-chat train (50) and test (50)
    gc_train_pairs, gc_test_pairs = build_disjoint_gen_chat()

    def _encode_gc(pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
        qs = [q for q, _ in pairs]
        ans = [a for _, a in pairs]
        q_raw_pool = extract_hmid_pooled(
            model, tok, qs, l_split=l_split, max_length=int(gates["q_max_len"]), batch_size=50, device=device
        )
        prompts = [
            tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for q in qs
        ]
        toks = extract_token_hmid(
            model,
            prompts,
            ans,
            tok,
            l_split=l_split,
            q_max_len=int(gates["q_max_len"]),
            ans_max_len=int(gates["gen_chat_max_new_tokens"]) + 8,
            batch_size=25,
            device=device,
        )
        for i, r in enumerate(toks):
            r["h_q_pool"] = q_raw_pool[i].clone()
            r["raw_question"] = qs[i]
            r["gold_answer"] = ans[i]
        return toks

    gc_train = _encode_gc(gc_train_pairs)
    gc_test = _encode_gc(gc_test_pairs)
    state_first_tok_ids = [int(tok(s, add_special_tokens=False)["input_ids"][0]) for s in STATES]

    payload = {
        "meta": {
            "model_id": gates["qwen_model_id"],
            "l_split": l_split,
            "states": list(STATES),
            "state_first_tok_ids": state_first_tok_ids,
            "lexical_empirical": {"p1_held_acc": lex_p1, "p2_held_acc": lex_p2},
        },
        "unique_turn_hmid": unique_turn_hmid,
        "unique_turn_texts": unique_texts,
        "train_zca_mu": zca_mu.to(torch.bfloat16),
        "train_zca_mat": zca_mat,
        "p1": p1_enc,
        "p2": p2_enc,
        "gen_chat_train": gc_train,
        "gen_chat_test": gc_test,
    }
    out_path = HMID_CACHE_DIR / "prose_p1_p2_hmid.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"[cache_v1_11] Saved {out_path} ({len(unique_texts)} unique turns) in {time.perf_counter() - t0:.2f}s", flush=True)
    return out_path


def _loc_to_state(loc: str) -> int:
    s = (loc or "").strip().lower()
    if s in ("", "-", "null", "dne", "none", "\u2212"):
        return 0
    if s in ("unk", "?", "unknown"):
        return 1
    return 2


def _load_full_unsegmented_propara(raw_dir: Path) -> dict[str, Any]:
    shas: dict[str, str] = {}
    for name, expected in _EXPECTED_PROPARA_SHA.items():
        p = raw_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing ProPara raw file: {p}")
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != expected:
            raise RuntimeError(f"SHA mismatch for {name}: {h} != {expected}")
        shas[name] = h

    action_map = {"NONE": 0, "CREATE": 1, "MOVE": 2, "DESTROY": 3}
    splits: dict[str, list[dict[str, Any]]] = {}
    for sp in ("train", "dev", "test"):
        rows: list[dict[str, Any]] = []
        with (raw_dir / f"propara.run1.{sp}.json").open() as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)["instance"]
                parts = raw.split("++++")
                _, para_id, step, sentence, entity, _, _, _, action, _, loc_from, loc_to = parts[:12]
                ent = entity.strip().lower()
                sent = sentence.strip()
                act = action.strip().upper()
                rows.append(
                    {
                        "para_id": str(para_id),
                        "step": int(step),
                        "entity": ent,
                        "text": f"Participant: {ent} | Step: {sent}",
                        "action_id": int(action_map.get(act, 0)),
                        "cur_state": _loc_to_state(loc_from),
                        "next_state": _loc_to_state(loc_to),
                    }
                )
        splits[sp] = rows

    train_ents = sorted({r["entity"] for r in splits["train"]})
    test_ents = {r["entity"] for r in splits["test"]}
    held_ents = sorted(e for e in test_ents if e not in set(train_ents))
    return {"splits": splits, "train_entities": train_ents, "held_entities": held_ents, "raw_shas": shas}


def build_propara_p3_cache(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    gates: dict[str, Any],
    device: torch.device,
) -> Path:
    t0 = time.perf_counter()
    raw = _load_full_unsegmented_propara(PROPARA_RAW_DIR)
    payload: dict[str, Any] = {
        "meta": {
            "model_id": gates["qwen_model_id"],
            "l_split": int(gates["l_split"]),
            "raw_shas": raw["raw_shas"],
            "train_entities": raw["train_entities"],
            "held_entities": raw["held_entities"],
            "unsegmented": True,
        }
    }
    for sp in ("train", "dev", "test"):
        rows = raw["splits"][sp]
        h_mid = extract_hmid_pooled(
            model, tok, [r["text"] for r in rows], l_split=int(gates["l_split"]), max_length=64, batch_size=128, device=device
        )
        payload[sp] = {
            "h_mid": h_mid,
            "next_state": torch.tensor([r["next_state"] for r in rows], dtype=torch.long),
            "cur_state": torch.tensor([r["cur_state"] for r in rows], dtype=torch.long),
            "action_id": torch.tensor([r["action_id"] for r in rows], dtype=torch.long),
            "para_ids": [r["para_id"] for r in rows],
            "steps": [r["step"] for r in rows],
            "participant_names": [r["entity"] for r in rows],
        }
    out_path = HMID_CACHE_DIR / "propara_p3_hmid.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"[cache_v1_11] Saved {out_path} in {time.perf_counter() - t0:.2f}s", flush=True)
    return out_path


def ensure_caches(device: torch.device | None = None, force: bool = False) -> tuple[Path, Path]:
    p12 = HMID_CACHE_DIR / "prose_p1_p2_hmid.pt"
    p3 = HMID_CACHE_DIR / "propara_p3_hmid.pt"
    if not force and p12.is_file() and p3.is_file():
        return p12, p3
    gates = load_gates()
    dev = device if device is not None else configure_determinism("cuda:0")
    seed_everything(int(gates["plumbing_seed"]))
    tok, model = load_frozen_qwen3(str(gates["qwen_model_id"]), dev)
    if force or not p12.is_file():
        build_prose_cache(model, tok, gates, dev)
    if force or not p3.is_file():
        build_propara_p3_cache(model, tok, gates, dev)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return p12, p3


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache Qwen3-0.6B H_mid for v1.11:2.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    dev = configure_determinism(args.device)
    ensure_caches(dev, force=args.force)


if __name__ == "__main__":
    main()
