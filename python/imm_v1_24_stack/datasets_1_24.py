"""Stage 1.24 Zero-Leak Multi-Block-Size Datasets (block_size in {16, 32}; <=512 BPE Train + Frozen Val/Test)."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import glob
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_19_ext.datasets_1_19 import (
    BABILONG_TASKS,
    BABILONG_TEST_LENGTHS,
    BLOCK_SIZE,
    DEFAULT_DATASET_DIR,
    MAX_TRAIN_SEQ_LEN,
    PAD_ID,
    ROOM_TO_IDX,
    ROOMS,
    SEP_ID,
    STATEBENCH_CONFIGS,
    VOCAB_SIZE,
    BabilongExample,
    StateBenchExample,
    _bucket_u2,
    _collect_hi_instances,
    _sha256_bytes,
    _sha256_file,
    left_pad_to_block,
    verify_dataset_integrity,
)
from imm_v1_20_bwd.datasets_1_20 import (
    DEFAULT_PG19_DISTRACTORS_PATH,
    BabilongDistractorExample,
    _assemble_distractor_example,
    _BaseBabilongRaw,
    _encode_sentence_pair,
    _PreTokSentence,
    _split_babi_sentences,
    collate_babilong_diagnostic_masks,
    load_v1_20_datasets,
)

DEFAULT_V122_DATASET_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_22_scale_datasets"
)


def _largest_int(vals: Any) -> int:
    arr = np.asarray(list(vals), dtype=np.int64)
    return int(np.amax(arr)) if arr.size > 0 else 0


def _ceil_to_block(length: int, block_size: int) -> int:
    bs = int(block_size)
    rem = int(length) % bs
    return int(length) if rem == 0 else int(length) + (bs - rem)


def collate_babilong_batch(
    examples: list[BabilongExample] | list[BabilongDistractorExample],
    device: torch.device | str = "cpu",
    block_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad a batch of BABILong sequences to a multiple of block_size -> (input_ids [B, T_tok], labels [B])."""
    bs = int(block_size)
    raw_len = _largest_int([len(e.input_ids) for e in examples])
    padded_len = _ceil_to_block(raw_len if raw_len > 0 else bs, bs)
    arr = np.full((len(examples), padded_len), PAD_ID, dtype=np.int64)
    lbl = np.empty((len(examples),), dtype=np.int64)
    for i, ex in enumerate(examples):
        n = len(ex.input_ids)
        arr[i, padded_len - n :] = ex.input_ids
        lbl[i] = ex.label
    return torch.from_numpy(arr).to(device), torch.from_numpy(lbl).to(device)


def collate_statebench_batch(
    examples: list[StateBenchExample],
    device: torch.device | str = "cpu",
    block_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Left-pad StateBench prefixes and 5 choices to multiples of block_size."""
    bs = int(block_size)
    b = len(examples)
    raw_p = _largest_int([len(e.prefix_ids) for e in examples])
    raw_c = _largest_int([len(c) for e in examples for c in e.choices_ids])
    pad_p = _ceil_to_block(raw_p if raw_p > 0 else bs, bs)
    pad_c = _ceil_to_block(raw_c if raw_c > 0 else bs, bs)
    p_arr = np.full((b, pad_p), PAD_ID, dtype=np.int64)
    c_arr = np.full((b, 5, pad_c), PAD_ID, dtype=np.int64)
    lbl = np.empty((b,), dtype=np.int64)
    for i, ex in enumerate(examples):
        np_i = len(ex.prefix_ids)
        p_arr[i, pad_p - np_i :] = ex.prefix_ids
        for ci, c_ids in enumerate(ex.choices_ids):
            nc = len(c_ids)
            c_arr[i, ci, pad_c - nc :] = c_ids
        lbl[i] = ex.label
    return (
        torch.from_numpy(p_arr).to(device),
        torch.from_numpy(c_arr).to(device),
        torch.from_numpy(lbl).to(device),
    )


def _load_expanded_statebench_train(
    root_119: Path,
    tok: Tokenizer,
    hi_insts: set[str],
    frozen_sb: dict[str, list[StateBenchExample]],
    seq_limit: int = MAX_TRAIN_SEQ_LEN,
) -> tuple[list[StateBenchExample], dict[str, Any]]:
    sb_base = root_119 / "state-bench" / "data"
    train_exs: list[StateBenchExample] = []
    tr_insts: set[str] = set()
    tr_ex_ids: set[str] = set()
    tr_hashes: set[str] = set()
    per_cfg_counts: dict[str, int] = {}

    for cfg in STATEBENCH_CONFIGS:
        family = "structured" if cfg.startswith("integer-code") else "prose"
        complexity = cfg.split("--")[-1]
        u2_files = sorted(glob.glob(str(sb_base / cfg / "test__tokens_under_2k*.parquet")))
        cands: list[tuple[str, str, str, list[str], int]] = []
        for fn in u2_files:
            tab = pq.read_table(
                fn,
                columns=["source_instance_id", "source_example_id", "prefix", "choices", "correct_choice_index"],
            )
            for sid, seid, pfx, ch, lbl in zip(
                tab["source_instance_id"].to_pylist(),
                tab["source_example_id"].to_pylist(),
                tab["prefix"].to_pylist(),
                tab["choices"].to_pylist(),
                tab["correct_choice_index"].to_pylist(),
            ):
                if sid in hi_insts:
                    continue
                if _bucket_u2(str(sid)) < 660:
                    cands.append((str(sid), str(seid), str(pfx), [str(c) for c in ch], int(lbl)))
        cands.sort(key=lambda r: (r[0], r[1]))

        cfg_cnt = 0
        chunk_sz = 128
        for off in range(0, len(cands), chunk_sz):
            batch = cands[off : off + chunk_sz]
            enc_p = tok.encode_batch([r[2] for r in batch])
            enc_c = tok.encode_batch([c for r in batch for c in r[3]])
            for bi, (sid, seid, pfx, ch, lbl) in enumerate(batch):
                p_raw = enc_p[bi].ids
                p_pad = left_pad_to_block(p_raw)
                c_raw_list = [[SEP_ID] + enc_c[bi * 5 + ci].ids for ci in range(5)]
                c_pads = tuple(left_pad_to_block(cr) for cr in c_raw_list)
                largest_c = _largest_int([len(cp) for cp in c_pads])
                if len(p_pad) + largest_c > int(seq_limit):
                    continue
                txt_h = _sha256_bytes((pfx + "\n" + "\n".join(ch)).encode("utf-8"))
                tr_insts.add(sid)
                tr_ex_ids.add(seid)
                tr_hashes.add(txt_h)
                train_exs.append(
                    StateBenchExample(
                        config=cfg,
                        family=family,
                        complexity=complexity,
                        split="train",
                        source_instance_id=sid,
                        source_example_id=seid,
                        prefix_ids=p_pad,
                        choices_ids=c_pads,
                        label=lbl,
                        raw_prefix_len=len(p_raw),
                        raw_max_choice_len=_largest_int([len(cr) for cr in c_raw_list]),
                    )
                )
                cfg_cnt += 1
        per_cfg_counts[cfg] = cfg_cnt

    eval_insts: set[str] = set()
    eval_ex_ids: set[str] = set()
    for sp in ("val", "test_1x", "test_4x", "test_16x"):
        for ex in frozen_sb[sp]:
            eval_insts.add(ex.source_instance_id)
            eval_ex_ids.add(ex.source_example_id)

    assert len(tr_insts & eval_insts) == 0
    assert len(tr_ex_ids & eval_ex_ids) == 0
    tr_len_top = _largest_int([len(e.prefix_ids) + _largest_int([len(c) for c in e.choices_ids]) for e in train_exs])
    assert tr_len_top <= int(seq_limit)
    return train_exs, {"expanded_train_count": len(train_exs), "per_config_expanded_train": per_cfg_counts}


def _load_expanded_babilong_train(
    root_119: Path,
    tok: Tokenizer,
    frozen_bb_val: list[BabilongExample],
    val_offset: int = 1500,
    val_per_task: int = 200,
    seq_limit: int = MAX_TRAIN_SEQ_LEN,
) -> tuple[list[_BaseBabilongRaw], list[BabilongExample], dict[str, Any]]:
    bb_train_raw: list[_BaseBabilongRaw] = []
    bb_train_exs: list[BabilongExample] = []
    per_task_counts: dict[str, int] = {}
    tr_hashes: set[str] = set()
    va_hashes: set[str] = set()
    val_check_items: list[BabilongExample] = []

    for task in BABILONG_TASKS:
        p_tr = root_119 / "babilong-train-5k-samples" / "data" / task / "0k.json"
        raw_tr = json.loads(p_tr.read_text(encoding="utf-8"))
        enc_i = tok.encode_batch([str(item["input"]) for item in raw_tr])
        enc_q = tok.encode_batch([str(item["question"]) for item in raw_tr])

        kept_items: list[tuple[int, str, str, int, tuple[int, ...], list[int], str]] = []
        for idx, item in enumerate(raw_tr):
            inp = str(item["input"])
            q = str(item["question"])
            tgt = str(item["target"]).strip()
            if tgt not in ROOM_TO_IDX:
                raise ValueError(f"Unknown BABILong target {tgt!r} in {p_tr}")
            lbl = ROOM_TO_IDX[tgt]
            ids_raw = enc_i[idx].ids + [SEP_ID] + enc_q[idx].ids
            ids_pad = left_pad_to_block(ids_raw)
            if len(ids_pad) > int(seq_limit):
                continue
            full_s = inp + "\n" + q
            full_h = _sha256_bytes(full_s.encode("utf-8"))
            kept_items.append((idx, inp, full_h, lbl, ids_pad, enc_q[idx].ids, str(len(ids_raw))))

        task_va_hashes: set[str] = set()
        for pos_k, (_, _, full_h, lbl, ids_pad, _, raw_len_s) in enumerate(kept_items):
            if val_offset <= pos_k < (val_offset + val_per_task):
                task_va_hashes.add(full_h)
                va_hashes.add(full_h)
                val_check_items.append(
                    BabilongExample(
                        task=task,
                        length_tag="0k",
                        split="val",
                        input_ids=ids_pad,
                        label=lbl,
                        raw_len=int(raw_len_s),
                    )
                )

        task_tr_cnt = 0
        for pos_k, (idx, inp, full_h, lbl, ids_pad, q_ids, raw_len_s) in enumerate(kept_items):
            if val_offset <= pos_k < (val_offset + val_per_task) or full_h in task_va_hashes:
                continue
            tr_hashes.add(full_h)
            fact_sents = _split_babi_sentences(inp)
            fact_toks = _encode_sentence_pair(tok, fact_sents)
            bb_train_raw.append(
                _BaseBabilongRaw(
                    task=task,
                    split="train",
                    label=lbl,
                    fact_sents=tuple(fact_toks),
                    question_ids=tuple(q_ids),
                    base_input_ids=ids_pad,
                )
            )
            bb_train_exs.append(
                BabilongExample(
                    task=task,
                    length_tag="0k",
                    split="train",
                    input_ids=ids_pad,
                    label=lbl,
                    raw_len=int(raw_len_s),
                )
            )
            task_tr_cnt += 1
        per_task_counts[task] = task_tr_cnt

    assert len(val_check_items) == len(frozen_bb_val)
    assert len(tr_hashes & va_hashes) == 0
    return bb_train_raw, bb_train_exs, {"expanded_train_count": len(bb_train_raw), "per_task_expanded_train": per_task_counts}


def build_babilong_distractor_epoch_1_24(
    ds: dict[str, Any],
    seed: int,
    epoch: int,
    mix_prob: float = 0.75,
    seq_limit: int = MAX_TRAIN_SEQ_LEN,
) -> list[BabilongDistractorExample]:
    """Deterministically build one distractor-mixed expanded BABILong epoch (<= seq_limit BPE)."""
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
                max_seq_len=seq_limit,
                length_tag="0k_mix",
            )
        )
    return out


def load_v1_24_datasets(gates: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load verified Stage 1.24 zero-leak cache + frozen val/test splits + PG-19 distractors."""
    g = gates or {}
    root_119 = Path(g.get("v119_dataset_dir", DEFAULT_DATASET_DIR))
    v122_dir = Path(g.get("v122_dataset_dir", DEFAULT_V122_DATASET_DIR))
    pg_path = Path(g.get("pg19_distractors_path", DEFAULT_PG19_DISTRACTORS_PATH))
    pg_sha = _sha256_file(pg_path)
    seq_limit = int(g.get("max_train_seq_len", MAX_TRAIN_SEQ_LEN))
    val_offset = int(g.get("bb_val_offset", 1500))
    val_per_task = int(g.get("bb_val_per_task", 200))

    ds_120 = load_v1_20_datasets(g)
    tok: Tokenizer = ds_120["tokenizer"]

    cache_key = f"v1_22:{ds_120['cache_key']}:{pg_sha}:{val_offset}:{val_per_task}:{seq_limit}"
    cache_path = v122_dir / "encoded_cache_1_22.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("cache_key") == cache_key:
            cached["tokenizer"] = tok
            assert len(cached["bb_train_raw"]) == 13650
            assert int(cached["pg19_train_count"]) == 2465
            assert int(cached["pg19_val_count"]) == 435
            return cached

    hi_insts = _collect_hi_instances(root_119 / "state-bench" / "data")
    sb_train_exp, sb_exp_meta = _load_expanded_statebench_train(
        root_119, tok, hi_insts, ds_120["statebench"], seq_limit=seq_limit
    )
    sb_splits = {
        "train": sb_train_exp,
        "val": ds_120["statebench"]["val"],
        "test_1x": ds_120["statebench"]["test_1x"],
        "test_4x": ds_120["statebench"]["test_4x"],
        "test_16x": ds_120["statebench"]["test_16x"],
    }
    bb_train_raw_exp, bb_train_exs_exp, bb_exp_meta = _load_expanded_babilong_train(
        root_119, tok, ds_120["babilong"]["val"], val_offset=val_offset, val_per_task=val_per_task, seq_limit=seq_limit
    )
    assert len(bb_train_raw_exp) == 13650
    assert int(ds_120["pg19_train_count"]) == 2465
    assert int(ds_120["pg19_val_count"]) == 435
    return {
        "cache_key": cache_key,
        "integrity": ds_120["integrity"],
        "tokenizer": tok,
        "tokenizer_path": ds_120["tokenizer_path"],
        "tokenizer_sha256": ds_120["tokenizer_sha256"],
        "tokenizer_vocab_size": ds_120["tokenizer_vocab_size"],
        "room_token_patterns": ds_120["room_token_patterns"],
        "pg19_sha256": pg_sha,
        "pg19_train_count": ds_120["pg19_train_count"],
        "pg19_val_count": ds_120["pg19_val_count"],
        "pg19_overlap_audit": ds_120["pg19_overlap_audit"],
        "pg19_train_toks": ds_120["pg19_train_toks"],
        "pg19_val_toks": ds_120["pg19_val_toks"],
        "statebench": sb_splits,
        "statebench_meta": {**ds_120["statebench_meta"], "expanded_train_meta": sb_exp_meta},
        "babilong": {"train": bb_train_exs_exp, "val": ds_120["babilong"]["val"], "test": ds_120["babilong"]["test"]},
        "babilong_meta": {**ds_120["babilong_meta"], "expanded_train_meta": bb_exp_meta},
        "bb_train_raw": bb_train_raw_exp,
        "bb_val_raw": ds_120["bb_val_raw"],
        "val_short_haystack": ds_120["val_short_haystack"],
        "val_short_haystack_with_distractors": ds_120["val_short_haystack_with_distractors"],
    }


__all__ = [
    "BABILONG_TASKS",
    "BABILONG_TEST_LENGTHS",
    "BLOCK_SIZE",
    "MAX_TRAIN_SEQ_LEN",
    "PAD_ID",
    "ROOMS",
    "STATEBENCH_CONFIGS",
    "VOCAB_SIZE",
    "BabilongDistractorExample",
    "BabilongExample",
    "StateBenchExample",
    "build_babilong_distractor_epoch_1_24",
    "collate_babilong_batch",
    "collate_babilong_diagnostic_masks",
    "collate_statebench_batch",
    "load_v1_24_datasets",
    "verify_dataset_integrity",
]
