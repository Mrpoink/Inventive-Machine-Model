"""Stage 1.20 External Datasets: Frozen v1.19 Splits + Distractor-Mixed BABILong Train & Short-Haystack Val."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import glob
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from imm_v1_19_ext.datasets_1_19 import (
    BABILONG_TASKS,
    BABILONG_TEST_LENGTHS,
    BLOCK_SIZE,
    BOS_ID,
    DEFAULT_DATASET_DIR,
    EOS_ID,
    MAX_TRAIN_SEQ_LEN,
    PAD_ID,
    ROOM_TO_IDX,
    ROOMS,
    SEP_ID,
    STATEBENCH_CONFIGS,
    VOCAB_SIZE,
    BabilongExample,
    StateBenchExample,
    collate_babilong_batch,
    collate_statebench_batch,
    left_pad_to_block,
    load_v1_19_datasets,
)

DEFAULT_PG19_DISTRACTORS_PATH = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_20_bwd_datasets/pg19_train_distractors.json"
)
DEFAULT_V120_DATASET_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_20_bwd_datasets"
)


@dataclass(frozen=True)
class BabilongDistractorExample:
    """BABILong example with optional distractor interleaving and diagnostic-only block masks.

    IMPORTANT: Models receive ONLY `input_ids`. `fact_block_mask` and `distractor_block_mask`
    are strictly diagnostic-only metadata used AFTER eval to log `beta_t` on facts vs distractors.
    """

    task: str
    length_tag: str
    split: str
    input_ids: tuple[int, ...]
    label: int
    raw_len: int
    fact_block_mask: tuple[bool, ...]
    distractor_block_mask: tuple[bool, ...]


@dataclass(frozen=True)
class _PreTokSentence:
    ids_first: tuple[int, ...]
    ids_cont: tuple[int, ...]


@dataclass(frozen=True)
class _BaseBabilongRaw:
    task: str
    split: str
    label: int
    fact_sents: tuple[_PreTokSentence, ...]
    question_ids: tuple[int, ...]
    base_input_ids: tuple[int, ...]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _split_babi_sentences(text: str) -> list[str]:
    parts = text.strip().split(". ")
    out: list[str] = []
    for idx, part in enumerate(parts):
        s = part.strip()
        if not s:
            continue
        if idx < len(parts) - 1 and not s.endswith("."):
            s = s + "."
        out.append(s)
    return out


def _encode_sentence_pair(tok: Tokenizer, sents: list[str]) -> list[_PreTokSentence]:
    if not sents:
        return []
    enc0 = tok.encode_batch(sents)
    enc1 = tok.encode_batch([" " + s for s in sents])
    return [
        _PreTokSentence(ids_first=tuple(e0.ids), ids_cont=tuple(e1.ids))
        for e0, e1 in zip(enc0, enc1)
    ]


def _check_zero_64char_overlap(
    root_119: Path,
    sb_splits: dict[str, list[StateBenchExample]],
    pg_train: list[str],
    pg_val: list[str],
    tok: Tokenizer,
) -> dict[str, int]:
    """Assert 0 64-char substring overlap between PG19 distractors and ALL StateBench + BABILong val/test splits."""
    assert len(set(pg_train) & set(pg_val)) == 0, "PG19 train and val sentences overlap"
    pg_all = list(pg_train) + list(pg_val)
    pg64: set[str] = set()
    pg_short: set[str] = set()
    for s in pg_all:
        if len(s) < 64:
            pg_short.add(s)
        else:
            for i in range(0, len(s) - 63):
                pg64.add(s[i : i + 64])

    # 1. Check StateBench val, test_1x, test_4x, test_16x
    eval_sb_ids: set[str] = set()
    for sp in ("val", "test_1x", "test_4x", "test_16x"):
        for ex in sb_splits[sp]:
            eval_sb_ids.add(ex.source_example_id)

    sb_base = root_119 / "state-bench" / "data"
    sb_hits = 0
    for cfg in STATEBENCH_CONFIGS:
        for fn in sorted(glob.glob(str(sb_base / cfg / "*.parquet"))):
            tab = pq.read_table(fn, columns=["source_example_id", "prefix", "choices"])
            for seid, pfx, ch in zip(
                tab["source_example_id"].to_pylist(),
                tab["prefix"].to_pylist(),
                tab["choices"].to_pylist(),
            ):
                if str(seid) not in eval_sb_ids:
                    continue
                txt = str(pfx) + "\n" + "\n".join(str(c) for c in ch)
                for ps in pg_short:
                    if ps in txt:
                        sb_hits += 1
                for i in range(0, max(0, len(txt) - 63), 8):
                    if txt[i : i + 64] in pg64:
                        sb_hits += 1
                        break
    assert sb_hits == 0, f"Found {sb_hits} 64-char overlaps between PG19 distractors and StateBench val/test"

    # 2. Check BABILong val_0k and test 0k..32k
    bb_hits = 0
    for task in BABILONG_TASKS:
        p_tr = root_119 / "babilong-train-5k-samples" / "data" / task / "0k.json"
        raw_tr = json.loads(p_tr.read_text(encoding="utf-8"))
        kept = 0
        for item in raw_tr:
            ids_raw = tok.encode(str(item["input"])).ids + [SEP_ID] + tok.encode(str(item["question"])).ids
            if len(left_pad_to_block(ids_raw)) > MAX_TRAIN_SEQ_LEN:
                continue
            kept += 1
            if kept > 1500:
                txt = str(item["input"]) + "\n" + str(item["question"])
                for ps in pg_short:
                    if ps in txt:
                        bb_hits += 1
                for i in range(0, max(0, len(txt) - 63), 8):
                    if txt[i : i + 64] in pg64:
                        bb_hits += 1
                        break
            if kept >= 1700:
                break

        for lt in BABILONG_TEST_LENGTHS:
            p_te = root_119 / "babilong" / "data" / task / f"{lt}.json"
            raw_te = json.loads(p_te.read_text(encoding="utf-8"))
            for item in raw_te:
                txt = str(item["input"]) + "\n" + str(item["question"])
                for ps in pg_short:
                    if ps in txt:
                        bb_hits += 1
                for i in range(0, max(0, len(txt) - 63), 16):
                    if txt[i : i + 64] in pg64:
                        bb_hits += 1
                        break
    assert bb_hits == 0, f"Found {bb_hits} 64-char overlaps between PG19 distractors and BABILong val/test"

    return {"statebench_64char_overlaps": sb_hits, "babilong_64char_overlaps": bb_hits}


def _assemble_distractor_example(
    base: _BaseBabilongRaw,
    dist_pool: list[_PreTokSentence],
    rng: np.random.Generator,
    mix_prob: float,
    min_dist: int = 1,
    max_dist: int = 4,
    max_seq_len: int = MAX_TRAIN_SEQ_LEN,
    length_tag: str = "0k_mix",
) -> BabilongDistractorExample:
    """Interleave 1-4 PG19 distractor sentences before/between bAbI fact sentences within <= max_seq_len."""
    n_facts = len(base.fact_sents)
    q_tail = [SEP_ID] + list(base.question_ids)

    # Determine base token length (all facts, 0 distractors)
    cur_facts_len = len(base.fact_sents[0].ids_first) + sum(len(s.ids_cont) for s in base.fact_sents[1:])
    assert ((cur_facts_len + len(q_tail) + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE <= max_seq_len

    chosen_dists: list[tuple[int, _PreTokSentence]] = []
    if float(rng.random()) < float(mix_prob) and dist_pool:
        n_want = int(rng.integers(int(min_dist), int(max_dist) + 1))
        cur_ctx_len = cur_facts_len
        for _ in range(n_want):
            d_idx = int(rng.integers(0, len(dist_pool)))
            d_sent = dist_pool[d_idx]
            slot = int(rng.integers(0, n_facts + 1))  # 0=before first fact, n_facts=after last fact (before question)
            # Compute exact delta if inserted at slot
            if slot == 0 and len(chosen_dists) == 0 and n_facts > 0:
                # First sentence becomes distractor (ids_first), old first fact becomes ids_cont
                delta = len(d_sent.ids_first) + (len(base.fact_sents[0].ids_cont) - len(base.fact_sents[0].ids_first))
            else:
                delta = len(d_sent.ids_cont)
            new_raw_len = cur_ctx_len + delta + len(q_tail)
            padded_len = ((new_raw_len + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
            if padded_len > max_seq_len:
                break
            chosen_dists.append((slot, d_sent))
            cur_ctx_len += delta

    # Merge facts and chosen distractors by slot while keeping relative order
    by_slot: dict[int, list[_PreTokSentence]] = {i: [] for i in range(n_facts + 1)}
    for slot, d_sent in chosen_dists:
        by_slot[slot].append(d_sent)

    seq_items: list[tuple[int, _PreTokSentence]] = []  # (kind: 1=fact, 2=distractor)
    for fi in range(n_facts):
        for d_sent in by_slot[fi]:
            seq_items.append((2, d_sent))
        seq_items.append((1, base.fact_sents[fi]))
    for d_sent in by_slot[n_facts]:
        seq_items.append((2, d_sent))

    raw_ids: list[int] = []
    tok_kinds: list[int] = []  # 0=pad, 1=fact, 2=distractor, 3=question
    for pos, (kind, sent) in enumerate(seq_items):
        ids = sent.ids_first if pos == 0 else sent.ids_cont
        raw_ids.extend(ids)
        tok_kinds.extend([kind] * len(ids))

    raw_ids.extend(q_tail)
    tok_kinds.extend([3] * len(q_tail))

    rem = len(raw_ids) % BLOCK_SIZE
    pad = (BLOCK_SIZE - rem) % BLOCK_SIZE
    padded_ids = (PAD_ID,) * pad + tuple(raw_ids)
    padded_kinds = [0] * pad + tok_kinds
    assert len(padded_ids) <= max_seq_len and len(padded_ids) % BLOCK_SIZE == 0

    t_blk = len(padded_ids) // BLOCK_SIZE
    fact_blk: list[bool] = []
    dist_blk: list[bool] = []
    for bi in range(t_blk):
        blk_k = padded_kinds[bi * BLOCK_SIZE : (bi + 1) * BLOCK_SIZE]
        has_fact = any(k == 1 for k in blk_k)
        has_dist = any(k == 2 for k in blk_k)
        has_q = any(k == 3 for k in blk_k)
        fact_blk.append(has_fact and not has_dist)
        dist_blk.append(has_dist and not has_fact and not has_q)

    return BabilongDistractorExample(
        task=base.task,
        length_tag=length_tag,
        split=base.split,
        input_ids=padded_ids,
        label=base.label,
        raw_len=len(raw_ids),
        fact_block_mask=tuple(fact_blk),
        distractor_block_mask=tuple(dist_blk),
    )


def build_babilong_distractor_epoch(
    ds: dict[str, Any],
    seed: int,
    epoch: int,
    mix_prob: float = 0.75,
    max_seq_len: int = MAX_TRAIN_SEQ_LEN,
) -> list[BabilongDistractorExample]:
    """Deterministically build one distractor-mixed BABILong training epoch (<= max_seq_len BPE)."""
    rng = np.random.default_rng(int(seed) * 100003 + int(epoch) * 7919 + 17)
    base_items: list[_BaseBabilongRaw] = ds["bb_train_raw"]
    dist_pool: list[_PreTokSentence] = ds["pg19_train_toks"]
    out: list[BabilongDistractorExample] = []
    for item in base_items:
        out.append(
            _assemble_distractor_example(
                item,
                dist_pool,
                rng=rng,
                mix_prob=mix_prob,
                min_dist=1,
                max_dist=4,
                max_seq_len=max_seq_len,
                length_tag="0k_mix",
            )
        )
    return out


def collate_babilong_diagnostic_masks(
    examples: list[BabilongDistractorExample],
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad diagnostic-only block masks -> (fact_blk_mask [B, T_blk], distractor_blk_mask [B, T_blk]).

    NEVER pass these masks to any model! Used strictly AFTER eval to aggregate `beta_t`.
    """
    max_blk = max(len(e.input_ids) // BLOCK_SIZE for e in examples)
    f_arr = np.zeros((len(examples), max_blk), dtype=bool)
    d_arr = np.zeros((len(examples), max_blk), dtype=bool)
    for i, ex in enumerate(examples):
        nb = len(ex.fact_block_mask)
        f_arr[i, max_blk - nb :] = ex.fact_block_mask
        d_arr[i, max_blk - nb :] = ex.distractor_block_mask
    return torch.from_numpy(f_arr).to(device), torch.from_numpy(d_arr).to(device)


def load_v1_20_datasets(gates: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load frozen v1.19 datasets + PG19 distractors + pre-tokenized BABILong train/val_short_haystack."""
    ds_119 = load_v1_19_datasets(gates)
    root_119 = Path(gates["v119_dataset_dir"]) if gates and "v119_dataset_dir" in gates else DEFAULT_DATASET_DIR
    v120_dir = Path(gates["v120_dataset_dir"]) if gates and "v120_dataset_dir" in gates else DEFAULT_V120_DATASET_DIR
    v120_dir.mkdir(parents=True, exist_ok=True)
    pg_path = (
        Path(gates["pg19_distractors_path"])
        if gates and "pg19_distractors_path" in gates
        else DEFAULT_PG19_DISTRACTORS_PATH
    )
    pg_sha = _sha256_file(pg_path)
    tok: Tokenizer = ds_119["tokenizer"]

    bb_tr_per_task = int(gates.get("bb_train_per_task", 1500)) if gates else 1500
    bb_va_per_task = int(gates.get("bb_val_per_task", 200)) if gates else 200
    max_seq_len = int(gates.get("max_train_seq_len", MAX_TRAIN_SEQ_LEN)) if gates else MAX_TRAIN_SEQ_LEN
    cache_key = f"{ds_119['cache_key']}:{pg_sha}:{bb_tr_per_task}:{bb_va_per_task}:{max_seq_len}"
    cache_path = v120_dir / "encoded_cache_1_20.pt"

    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("cache_key") == cache_key:
            return {**ds_119, **cached}

    pg_data = json.loads(pg_path.read_text(encoding="utf-8"))
    pg_train_sents = [str(s) for s in pg_data["train_sentences"]]
    pg_val_sents = [str(s) for s in pg_data["val_sentences"]]
    overlap_audit = _check_zero_64char_overlap(root_119, ds_119["statebench"], pg_train_sents, pg_val_sents, tok)

    pg19_train_toks = _encode_sentence_pair(tok, pg_train_sents)
    pg19_val_toks = _encode_sentence_pair(tok, pg_val_sents)

    bb_train_raw: list[_BaseBabilongRaw] = []
    bb_val_raw: list[_BaseBabilongRaw] = []

    for task in BABILONG_TASKS:
        p_tr = root_119 / "babilong-train-5k-samples" / "data" / task / "0k.json"
        raw_tr = json.loads(p_tr.read_text(encoding="utf-8"))
        need = bb_tr_per_task + bb_va_per_task
        kept: list[_BaseBabilongRaw] = []
        for item in raw_tr:
            if len(kept) >= need:
                break
            inp = str(item["input"])
            q = str(item["question"])
            tgt = str(item["target"]).strip()
            lbl = ROOM_TO_IDX[tgt]
            enc_i = tok.encode(inp).ids
            enc_q = tok.encode(q).ids
            ids_pad = left_pad_to_block(enc_i + [SEP_ID] + enc_q)
            if len(ids_pad) > max_seq_len:
                continue
            fact_sents = _split_babi_sentences(inp)
            fact_toks = _encode_sentence_pair(tok, fact_sents)
            sp = "train" if len(kept) < bb_tr_per_task else "val"
            kept.append(
                _BaseBabilongRaw(
                    task=task,
                    split=sp,
                    label=lbl,
                    fact_sents=tuple(fact_toks),
                    question_ids=tuple(enc_q),
                    base_input_ids=ids_pad,
                )
            )
        assert len(kept) == need
        bb_train_raw.extend(kept[:bb_tr_per_task])
        bb_val_raw.extend(kept[bb_tr_per_task:])

    # Verify exact parity with v1.19 BABILong train & val splits
    assert len(bb_train_raw) == len(ds_119["babilong"]["train"])
    for r, ex in zip(bb_train_raw, ds_119["babilong"]["train"]):
        assert r.label == ex.label and r.task == ex.task and r.base_input_ids == ex.input_ids
    assert len(bb_val_raw) == len(ds_119["babilong"]["val"])
    for r, ex in zip(bb_val_raw, ds_119["babilong"]["val"]):
        assert r.label == ex.label and r.task == ex.task and r.base_input_ids == ex.input_ids

    # Build fixed deterministic val_short_haystack (600 items) using disjoint val_sentences
    rng_val = np.random.default_rng(12020)
    val_short_haystack: list[BabilongDistractorExample] = [
        _assemble_distractor_example(
            item,
            pg19_val_toks,
            rng=rng_val,
            mix_prob=1.0,
            min_dist=1,
            max_dist=4,
            max_seq_len=max_seq_len,
            length_tag="val_short_haystack",
        )
        for item in bb_val_raw
    ]
    assert len(val_short_haystack) == len(ds_119["babilong"]["val"])
    assert max(len(e.input_ids) for e in val_short_haystack) <= max_seq_len

    n_with_dist_val = sum(1 for e in val_short_haystack if any(e.distractor_block_mask))
    v120_payload = {
        "cache_key": cache_key,
        "pg19_sha256": pg_sha,
        "pg19_train_count": len(pg19_train_toks),
        "pg19_val_count": len(pg19_val_toks),
        "pg19_overlap_audit": overlap_audit,
        "pg19_train_toks": pg19_train_toks,
        "pg19_val_toks": pg19_val_toks,
        "bb_train_raw": bb_train_raw,
        "bb_val_raw": bb_val_raw,
        "val_short_haystack": val_short_haystack,
        "val_short_haystack_with_distractors": n_with_dist_val,
    }
    torch.save(v120_payload, cache_path)
    return {**ds_119, **v120_payload}
