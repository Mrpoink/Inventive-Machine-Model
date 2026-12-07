"""Stage 1.22 Gate S2 Zero-Leak Scale-Matched Datasets (Expanded <=512 BPE Train + Frozen Val/Test)."""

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

import glob
import hashlib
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
    collate_babilong_batch,
    collate_statebench_batch,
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
    load_v1_20_datasets,
)

DEFAULT_V122_DATASET_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_22_scale_datasets"
)


def _largest_int(vals: Any) -> int:
    arr = np.asarray(list(vals), dtype=np.int64)
    return int(np.amax(arr)) if arr.size > 0 else 0


def _load_expanded_statebench_train(
    root_119: Path,
    tok: Tokenizer,
    hi_insts: set[str],
    frozen_sb: dict[str, list[StateBenchExample]],
    max_seq_len: int = MAX_TRAIN_SEQ_LEN,
) -> tuple[list[StateBenchExample], dict[str, Any]]:
    """Load ALL authentic <=512 BPE StateBench train traces (bucket < 660, disjoint from val/test)."""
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
                max_c_pad = _largest_int([len(cp) for cp in c_pads])
                if len(p_pad) + max_c_pad > int(max_seq_len):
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

    # Gate S2 zero-leak assertions against ALL val/test splits (instance_id, example_id, text SHA-256)
    eval_insts: set[str] = set()
    eval_ex_ids: set[str] = set()
    for sp in ("val", "test_1x", "test_4x", "test_16x"):
        for ex in frozen_sb[sp]:
            eval_insts.add(ex.source_instance_id)
            eval_ex_ids.add(ex.source_example_id)

    assert len(tr_insts & eval_insts) == 0, "SB expanded train shares source_instance_id with val/test"
    assert len(tr_ex_ids & eval_ex_ids) == 0, "SB expanded train shares source_example_id with val/test"

    eval_hashes: set[str] = set()
    for cfg in STATEBENCH_CONFIGS:
        for fn in sorted(glob.glob(str(sb_base / cfg / "*.parquet"))):
            tab = pq.read_table(fn, columns=["source_example_id", "prefix", "choices"])
            for seid, pfx, ch in zip(
                tab["source_example_id"].to_pylist(),
                tab["prefix"].to_pylist(),
                tab["choices"].to_pylist(),
            ):
                if str(seid) in eval_ex_ids:
                    txt_h = _sha256_bytes((str(pfx) + "\n" + "\n".join(str(c) for c in ch)).encode("utf-8"))
                    eval_hashes.add(txt_h)
    assert len(tr_hashes & eval_hashes) == 0, "SB expanded train shares SHA-256 text with val/test"

    max_tr_len = _largest_int([len(e.prefix_ids) + _largest_int([len(c) for c in e.choices_ids]) for e in train_exs])
    assert max_tr_len <= int(max_seq_len), f"SB expanded train exceeded {max_seq_len}: {max_tr_len}"

    meta = {
        "expanded_train_count": len(train_exs),
        "per_config_expanded_train": per_cfg_counts,
        "max_bpe_len_train": max_tr_len,
        "overlap_instance_ids": 0,
        "overlap_example_ids": 0,
        "overlap_text_hashes": 0,
    }
    return train_exs, meta


def _load_expanded_babilong_train(
    root_119: Path,
    tok: Tokenizer,
    frozen_bb_val: list[BabilongExample],
    val_offset: int = 1500,
    val_per_task: int = 200,
    max_seq_len: int = MAX_TRAIN_SEQ_LEN,
) -> tuple[list[_BaseBabilongRaw], list[BabilongExample], dict[str, Any]]:
    """Load ALL <=512 BPE BABILong 0k train items EXCLUDING the frozen val_0k items (1500..1700)."""
    bb_train_raw: list[_BaseBabilongRaw] = []
    bb_train_exs: list[BabilongExample] = []
    per_task_counts: dict[str, int] = {}

    tr_hashes: set[str] = set()
    va_hashes: set[str] = set()
    tr_va_128: set[str] = set()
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
            if len(ids_pad) > int(max_seq_len):
                continue

            full_s = inp + "\n" + q
            full_h = _sha256_bytes(full_s.encode("utf-8"))
            for off in range(0, 0 if len(full_s) < 128 else len(full_s) - 127, 32):
                tr_va_128.add(full_s[off : off + 128])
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
            if val_offset <= pos_k < (val_offset + val_per_task):
                continue
            if full_h in task_va_hashes:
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

    # Exact parity check against frozen v1.19 val_0k
    assert len(val_check_items) == len(frozen_bb_val), "val_0k count mismatch"
    for a, b in zip(val_check_items, frozen_bb_val):
        assert a.task == b.task and a.label == b.label and a.input_ids == b.input_ids, "val_0k mismatch"

    assert len(tr_hashes & va_hashes) == 0, "BABILong expanded train overlaps frozen val_0k"

    # Zero-leak assertion against ALL BABILong test splits 0k..32k
    tr_va_hashes = tr_hashes | va_hashes
    for task in BABILONG_TASKS:
        for lt in BABILONG_TEST_LENGTHS:
            p_te = root_119 / "babilong" / "data" / task / f"{lt}.json"
            raw_te = json.loads(p_te.read_text(encoding="utf-8"))
            for item in raw_te:
                full_s = str(item["input"]) + "\n" + str(item["question"])
                if _sha256_bytes(full_s.encode("utf-8")) in tr_va_hashes:
                    raise AssertionError(f"BABILong expanded train/val overlaps test hash in {task}/{lt}")
                stop_c = 0 if len(full_s) < 128 else len(full_s) - 127
                for off in range(0, stop_c, 64):
                    if full_s[off : off + 128] in tr_va_128:
                        raise AssertionError(f"BABILong expanded train/val overlaps test 128-char in {task}/{lt}")

    max_tr_len = _largest_int([len(e.base_input_ids) for e in bb_train_raw])
    assert max_tr_len <= int(max_seq_len), f"BB expanded train exceeded {max_seq_len}: {max_tr_len}"

    meta = {
        "expanded_train_count": len(bb_train_raw),
        "per_task_expanded_train": per_task_counts,
        "max_bpe_len_train": max_tr_len,
        "overlap_train_val_hashes": 0,
        "overlap_test_hashes": 0,
        "overlap_test_128char": 0,
    }
    return bb_train_raw, bb_train_exs, meta


def _check_zero_32char_pg19_overlap(
    root_119: Path,
    sb_splits: dict[str, list[StateBenchExample]],
    pg_train: list[str],
    pg_val: list[str],
    tok: Tokenizer,
    val_offset: int = 1500,
    val_per_task: int = 200,
    max_seq_len: int = MAX_TRAIN_SEQ_LEN,
) -> dict[str, int]:
    """Gate S2: Assert 0 stride-1 32-char overlaps between PG-19 distractors and StateBench/BABILong splits."""
    assert len(set(pg_train) & set(pg_val)) == 0, "PG19 train and val sentences overlap"
    pg_all = list(pg_train) + list(pg_val)
    pg32: set[str] = set()
    pg_short: set[str] = set()
    for s in pg_all:
        if len(s) < 32:
            pg_short.add(s)
        else:
            for i in range(0, len(s) - 31):
                pg32.add(s[i : i + 32])

    # 1. StateBench: val, test_1x, test_4x, test_16x, and expanded train
    all_sb_ex_ids: set[str] = set()
    for sp in ("train", "val", "test_1x", "test_4x", "test_16x"):
        for ex in sb_splits[sp]:
            all_sb_ex_ids.add(ex.source_example_id)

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
                if str(seid) not in all_sb_ex_ids:
                    continue
                txt = str(pfx) + "\n" + "\n".join(str(c) for c in ch)
                for ps in pg_short:
                    if ps in txt:
                        sb_hits += 1
                stop_i = 0 if len(txt) < 32 else len(txt) - 31
                for i in range(0, stop_i):
                    if txt[i : i + 32] in pg32:
                        sb_hits += 1
                        break
    assert sb_hits == 0, f"Found {sb_hits} stride-1 32-char PG19 overlaps in StateBench"

    # 2. BABILong: expanded train, frozen val_0k, and test 0k..32k
    bb_hits = 0
    for task in BABILONG_TASKS:
        p_tr = root_119 / "babilong-train-5k-samples" / "data" / task / "0k.json"
        raw_tr = json.loads(p_tr.read_text(encoding="utf-8"))
        enc_i = tok.encode_batch([str(x["input"]) for x in raw_tr])
        enc_q = tok.encode_batch([str(x["question"]) for x in raw_tr])
        for idx, item in enumerate(raw_tr):
            if len(left_pad_to_block(enc_i[idx].ids + [SEP_ID] + enc_q[idx].ids)) > int(max_seq_len):
                continue
            txt = str(item["input"]) + "\n" + str(item["question"])
            for ps in pg_short:
                if ps in txt:
                    bb_hits += 1
            stop_i = 0 if len(txt) < 32 else len(txt) - 31
            for i in range(0, stop_i):
                if txt[i : i + 32] in pg32:
                    bb_hits += 1
                    break

        for lt in BABILONG_TEST_LENGTHS:
            p_te = root_119 / "babilong" / "data" / task / f"{lt}.json"
            raw_te = json.loads(p_te.read_text(encoding="utf-8"))
            for item in raw_te:
                txt = str(item["input"]) + "\n" + str(item["question"])
                for ps in pg_short:
                    if ps in txt:
                        bb_hits += 1
                stop_i = 0 if len(txt) < 32 else len(txt) - 31
                for i in range(0, stop_i):
                    if txt[i : i + 32] in pg32:
                        bb_hits += 1
                        break
    assert bb_hits == 0, f"Found {bb_hits} stride-1 32-char PG19 overlaps in BABILong"

    del val_offset, val_per_task
    return {
        "stride": 1,
        "ngram_chars": 32,
        "pg32_substrings": len(pg32),
        "statebench_32char_overlaps": sb_hits,
        "babilong_32char_overlaps": bb_hits,
    }


def build_babilong_distractor_epoch_1_22(
    ds: dict[str, Any],
    seed: int,
    epoch: int,
    mix_prob: float = 0.75,
    max_seq_len: int = MAX_TRAIN_SEQ_LEN,
) -> list[BabilongDistractorExample]:
    """Deterministically build one distractor-mixed expanded BABILong epoch (<= max_seq_len BPE)."""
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


def load_v1_22_datasets(gates: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify staged manifests, load frozen val/test splits + expanded <=512 train pools + Gate S2 audits."""
    g = gates or {}
    root_119 = Path(g.get("v119_dataset_dir", DEFAULT_DATASET_DIR))
    v122_dir = Path(g.get("v122_dataset_dir", DEFAULT_V122_DATASET_DIR))
    v122_dir.mkdir(parents=True, exist_ok=True)
    pg_path = Path(g.get("pg19_distractors_path", DEFAULT_PG19_DISTRACTORS_PATH))
    pg_sha = _sha256_file(pg_path)
    max_seq_len = int(g.get("max_train_seq_len", MAX_TRAIN_SEQ_LEN))
    val_offset = int(g.get("bb_val_offset", 1500))
    val_per_task = int(g.get("bb_val_per_task", 200))

    # Load frozen v1.19 + v1.20 splits (verifies dataset_manifest_sha256.json and tokenizer_1_19.json)
    ds_120 = load_v1_20_datasets(g)
    tok: Tokenizer = ds_120["tokenizer"]

    cache_key = f"v1_22:{ds_120['cache_key']}:{pg_sha}:{val_offset}:{val_per_task}:{max_seq_len}"
    cache_path = v122_dir / "encoded_cache_1_22.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("cache_key") == cache_key:
            cached["tokenizer"] = tok
            return cached

    hi_insts = _collect_hi_instances(root_119 / "state-bench" / "data")
    sb_train_exp, sb_exp_meta = _load_expanded_statebench_train(
        root_119,
        tok,
        hi_insts,
        ds_120["statebench"],
        max_seq_len=max_seq_len,
    )
    sb_splits = {
        "train": sb_train_exp,
        "val": ds_120["statebench"]["val"],
        "test_1x": ds_120["statebench"]["test_1x"],
        "test_4x": ds_120["statebench"]["test_4x"],
        "test_16x": ds_120["statebench"]["test_16x"],
    }

    bb_train_raw_exp, bb_train_exs_exp, bb_exp_meta = _load_expanded_babilong_train(
        root_119,
        tok,
        ds_120["babilong"]["val"],
        val_offset=val_offset,
        val_per_task=val_per_task,
        max_seq_len=max_seq_len,
    )

    pg_data = json.loads(pg_path.read_text(encoding="utf-8"))
    pg_train_sents = [str(s) for s in pg_data["train_sentences"]]
    pg_val_sents = [str(s) for s in pg_data["val_sentences"]]
    pg19_32_audit = _check_zero_32char_pg19_overlap(
        root_119,
        sb_splits,
        pg_train_sents,
        pg_val_sents,
        tok,
        val_offset=val_offset,
        val_per_task=val_per_task,
        max_seq_len=max_seq_len,
    )

    sb_meta = dict(ds_120["statebench_meta"])
    sb_meta["counts"] = {k: len(v) for k, v in sb_splits.items()}
    sb_meta["expanded_train_meta"] = sb_exp_meta

    bb_splits = {
        "train": bb_train_exs_exp,
        "val": ds_120["babilong"]["val"],
        "test": ds_120["babilong"]["test"],
    }
    bb_meta = dict(ds_120["babilong_meta"])
    bb_meta["counts"] = {
        **ds_120["babilong_meta"]["counts"],
        "train": len(bb_train_exs_exp),
    }
    bb_meta["expanded_train_meta"] = bb_exp_meta

    payload = {
        "cache_key": cache_key,
        "integrity": ds_120["integrity"],
        "tokenizer_path": ds_120["tokenizer_path"],
        "tokenizer_sha256": ds_120["tokenizer_sha256"],
        "tokenizer_vocab_size": ds_120["tokenizer_vocab_size"],
        "room_token_patterns": ds_120["room_token_patterns"],
        "pg19_sha256": pg_sha,
        "pg19_train_count": ds_120["pg19_train_count"],
        "pg19_val_count": ds_120["pg19_val_count"],
        "pg19_overlap_audit": ds_120["pg19_overlap_audit"],
        "pg19_32char_audit": pg19_32_audit,
        "pg19_train_toks": ds_120["pg19_train_toks"],
        "pg19_val_toks": ds_120["pg19_val_toks"],
        "statebench": sb_splits,
        "statebench_meta": sb_meta,
        "babilong": bb_splits,
        "babilong_meta": bb_meta,
        "bb_train_raw": bb_train_raw_exp,
        "bb_val_raw": ds_120["bb_val_raw"],
        "val_short_haystack": ds_120["val_short_haystack"],
        "val_short_haystack_with_distractors": ds_120["val_short_haystack_with_distractors"],
    }
    torch.save(payload, cache_path)
    payload["tokenizer"] = tok
    return payload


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
    "build_babilong_distractor_epoch_1_22",
    "collate_babilong_batch",
    "collate_statebench_batch",
    "load_v1_22_datasets",
    "verify_dataset_integrity",
]
