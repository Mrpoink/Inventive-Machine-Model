"""Authentic external datasets (StateBench + BABILong) and frozen ByteLevel BPE tokenizer for Stage 1.19."""

from __future__ import annotations

import os
import glob
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
_SCRATCH_ROOT = Path(os.environ.get("IMM_SCRATCH_DIR", str(Path(__file__).resolve().parents[2] / "scratch")))
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

PAD_ID = 0
BOS_ID = 1
SEP_ID = 2
EOS_ID = 3
BLOCK_SIZE = 8
MAX_TRAIN_SEQ_LEN = 512
VOCAB_SIZE = 2048

DEFAULT_DATASET_DIR = _SCRATCH_ROOT / "v1_19_ext_datasets"

STATEBENCH_CONFIGS: tuple[str, ...] = (
    "integer-code-modular--r-trivial",
    "integer-code-modular--aperiodic",
    "integer-code-modular--solvable",
    "integer-code-modular--periodic",
    "spreadsheet-cells-modular--r-trivial",
    "spreadsheet-cells-modular--aperiodic",
    "spreadsheet-cells-modular--solvable",
    "spreadsheet-cells-modular--periodic",
)

BABILONG_TASKS: tuple[str, ...] = ("qa1", "qa2", "qa3")
BABILONG_TEST_LENGTHS: tuple[str, ...] = ("0k", "1k", "4k", "16k", "32k")
ROOMS: tuple[str, ...] = ("bathroom", "bedroom", "garden", "hallway", "kitchen", "office")
ROOM_TO_IDX: dict[str, int] = {r: i for i, r in enumerate(ROOMS)}


@dataclass(frozen=True)
class StateBenchExample:
    config: str
    family: str
    complexity: str
    split: str
    source_instance_id: str
    source_example_id: str
    prefix_ids: tuple[int, ...]
    choices_ids: tuple[tuple[int, ...], ...]
    label: int
    raw_prefix_len: int
    raw_max_choice_len: int


@dataclass(frozen=True)
class BabilongExample:
    task: str
    length_tag: str
    split: str
    input_ids: tuple[int, ...]
    label: int
    raw_len: int


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _bucket_u2(source_instance_id: str) -> int:
    return int(hashlib.sha256(source_instance_id.encode("utf-8")).hexdigest()[:8], 16) % 1000


def _bucket_hi(source_instance_id: str) -> int:
    return int(hashlib.sha256(source_instance_id.encode("utf-8")).hexdigest()[:8], 16) % 2


def left_pad_to_block(ids: list[int], block_size: int = BLOCK_SIZE) -> tuple[int, ...]:
    if not ids:
        return (PAD_ID,) * block_size
    rem = len(ids) % block_size
    pad = (block_size - rem) % block_size
    return (PAD_ID,) * pad + tuple(int(x) for x in ids)


def verify_dataset_integrity(dataset_dir: Path | str = DEFAULT_DATASET_DIR) -> dict[str, Any]:
    """Verify staged dataset directory against dataset_manifest_sha256.json (hard fail on any mismatch)."""
    root = Path(dataset_dir)
    manifest_path = root / "dataset_manifest_sha256.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    if not files:
        raise ValueError(f"Empty files map in manifest: {manifest_path}")

    verified = 0
    for rel, meta in sorted(files.items()):
        fp = root / rel
        if not fp.exists():
            raise FileNotFoundError(f"Missing staged dataset file: {fp}")
        st_bytes = fp.stat().st_size
        exp_bytes = int(meta["bytes"])
        if st_bytes != exp_bytes:
            raise ValueError(f"Byte count mismatch for {rel}: got {st_bytes}, expected {exp_bytes}")
        got_sha = _sha256_file(fp)
        exp_sha = str(meta["sha256"])
        if got_sha != exp_sha:
            raise ValueError(f"SHA-256 mismatch for {rel}: got {got_sha}, expected {exp_sha}")
        verified += 1

    return {
        "dataset_dir": str(root),
        "verified_files": verified,
        "manifest_sha256": _sha256_file(manifest_path),
        "revisions": manifest.get("revisions", {}),
    }


def _collect_hi_instances(sb_base: Path) -> set[str]:
    hi: set[str] = set()
    for cfg in STATEBENCH_CONFIGS:
        for sp in ("test__tokens_4k", "test__tokens_8k", "test__tokens_16k"):
            files = sorted(glob.glob(str(sb_base / cfg / f"{sp}*.parquet")))
            if not files:
                raise FileNotFoundError(f"Missing {sp} parquet files for {cfg}")
            for fn in files:
                tab = pq.read_table(fn, columns=["source_instance_id"])
                hi.update(tab["source_instance_id"].to_pylist())
    return hi


def _build_or_load_tokenizer(root: Path, hi_insts: set[str]) -> tuple[Tokenizer, str]:
    tok_path = root / "tokenizer_1_19.json"
    if tok_path.exists():
        tok = Tokenizer.from_file(str(tok_path))
        assert tok.token_to_id("<PAD>") == PAD_ID
        assert tok.token_to_id("<BOS>") == BOS_ID
        assert tok.token_to_id("<SEP>") == SEP_ID
        assert tok.token_to_id("<EOS>") == EOS_ID
        assert tok.get_vocab_size() <= VOCAB_SIZE
        return tok, _sha256_file(tok_path)

    sb_base = root / "state-bench" / "data"
    corpus: list[str] = []
    for cfg in STATEBENCH_CONFIGS:
        files = sorted(glob.glob(str(sb_base / cfg / "test__tokens_under_2k*.parquet")))
        if not files:
            raise FileNotFoundError(f"Missing under_2k parquet files for {cfg}")
        rows: list[tuple[str, str, str, list[str]]] = []
        for fn in files:
            tab = pq.read_table(
                fn,
                columns=["source_instance_id", "source_example_id", "prefix", "choices", "token_length"],
            )
            for sid, seid, pfx, ch, tl in zip(
                tab["source_instance_id"].to_pylist(),
                tab["source_example_id"].to_pylist(),
                tab["prefix"].to_pylist(),
                tab["choices"].to_pylist(),
                tab["token_length"].to_pylist(),
            ):
                if sid in hi_insts or int(tl) > 515:
                    continue
                if _bucket_u2(sid) < 660:
                    rows.append((sid, seid, pfx, ch))
        rows.sort(key=lambda r: (r[0], r[1]))
        for _, _, pfx, ch in rows:
            corpus.append(pfx)
            corpus.extend(ch)

    for task in BABILONG_TASKS:
        p_json = root / "babilong-train-5k-samples" / "data" / task / "0k.json"
        data = json.loads(p_json.read_text(encoding="utf-8"))
        for ex in data[:2000]:
            corpus.append(str(ex["input"]))
            corpus.append(str(ex["question"]))

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=["<PAD>", "<BOS>", "<SEP>", "<EOS>"],
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    assert tok.token_to_id("<PAD>") == PAD_ID
    assert tok.token_to_id("<BOS>") == BOS_ID
    assert tok.token_to_id("<SEP>") == SEP_ID
    assert tok.token_to_id("<EOS>") == EOS_ID
    assert tok.get_vocab_size() <= VOCAB_SIZE
    tok.save(str(tok_path))
    return tok, _sha256_file(tok_path)


def _load_statebench(
    root: Path,
    tok: Tokenizer,
    hi_insts: set[str],
    sb_train_per_cfg: int = 230,
    sb_val_per_cfg: int = 50,
    sb_test_1x_per_cfg: int = 50,
    sb_test_4x_per_cfg: int = 50,
    sb_test_16x_per_cfg: int = 50,
) -> tuple[dict[str, list[StateBenchExample]], dict[str, Any]]:
    sb_base = root / "state-bench" / "data"
    splits: dict[str, list[StateBenchExample]] = {
        "train": [],
        "val": [],
        "test_1x": [],
        "test_4x": [],
        "test_16x": [],
    }
    split_insts: dict[str, set[str]] = {k: set() for k in splits}
    split_ex_ids: dict[str, set[str]] = {k: set() for k in splits}
    split_hashes: dict[str, set[str]] = {k: set() for k in splits}
    per_cfg_counts: dict[str, dict[str, int]] = {}

    for cfg in STATEBENCH_CONFIGS:
        family = "structured" if cfg.startswith("integer-code") else "prose"
        complexity = cfg.split("--")[-1]

        # 1. under_2k -> train / val / test_1x (strict BPE block len <= 512)
        u2_files = sorted(glob.glob(str(sb_base / cfg / "test__tokens_under_2k*.parquet")))
        cand_tr: list[tuple[str, str, str, list[str], int]] = []
        cand_va: list[tuple[str, str, str, list[str], int]] = []
        cand_te: list[tuple[str, str, str, list[str], int]] = []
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
                b = _bucket_u2(sid)
                rec = (str(sid), str(seid), str(pfx), [str(c) for c in ch], int(lbl))
                if b < 660:
                    cand_tr.append(rec)
                elif b < 830:
                    cand_va.append(rec)
                else:
                    cand_te.append(rec)

        cand_tr.sort(key=lambda r: (r[0], r[1]))
        cand_va.sort(key=lambda r: (r[0], r[1]))
        cand_te.sort(key=lambda r: (r[0], r[1]))

        def _encode_u2_list(cands: list[tuple[str, str, str, list[str], int]], limit: int, sp_name: str) -> list[StateBenchExample]:
            out: list[StateBenchExample] = []
            # Batch-encode in chunks of 128 for fast Rust BPE tokenization
            chunk_sz = 128
            for off in range(0, len(cands), chunk_sz):
                if len(out) >= limit:
                    break
                batch = cands[off : off + chunk_sz]
                pfxs = [r[2] for r in batch]
                chs_flat = [c for r in batch for c in r[3]]
                enc_p = tok.encode_batch(pfxs)
                enc_c = tok.encode_batch(chs_flat)
                for bi, (sid, seid, pfx, ch, lbl) in enumerate(batch):
                    if len(out) >= limit:
                        break
                    p_raw = enc_p[bi].ids
                    p_pad = left_pad_to_block(p_raw)
                    c_raw_list = [[SEP_ID] + enc_c[bi * 5 + ci].ids for ci in range(5)]
                    c_pads = tuple(left_pad_to_block(cr) for cr in c_raw_list)
                    max_c_pad = max(len(cp) for cp in c_pads)
                    if len(p_pad) + max_c_pad > MAX_TRAIN_SEQ_LEN:
                        continue
                    txt_h = _sha256_bytes((pfx + "\n" + "\n".join(ch)).encode("utf-8"))
                    split_insts[sp_name].add(sid)
                    split_ex_ids[sp_name].add(seid)
                    split_hashes[sp_name].add(txt_h)
                    out.append(
                        StateBenchExample(
                            config=cfg,
                            family=family,
                            complexity=complexity,
                            split=sp_name,
                            source_instance_id=sid,
                            source_example_id=seid,
                            prefix_ids=p_pad,
                            choices_ids=c_pads,
                            label=lbl,
                            raw_prefix_len=len(p_raw),
                            raw_max_choice_len=max(len(cr) for cr in c_raw_list),
                        )
                    )
            return out

        tr_ex = _encode_u2_list(cand_tr, sb_train_per_cfg, "train")
        va_ex = _encode_u2_list(cand_va, sb_val_per_cfg, "val")
        te1_ex = _encode_u2_list(cand_te, sb_test_1x_per_cfg, "test_1x")

        # 2. test_4x (from test__tokens_4k, even hash bucket so 0 overlap with test_16x)
        f4_files = sorted(glob.glob(str(sb_base / cfg / "test__tokens_4k*.parquet")))
        cand_4x: list[tuple[str, str, str, list[str], int]] = []
        for fn in f4_files:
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
                if _bucket_hi(sid) == 0:
                    cand_4x.append((str(sid), str(seid), str(pfx), [str(c) for c in ch], int(lbl)))
        cand_4x.sort(key=lambda r: (r[0], r[1]))

        def _encode_hi_list(cands: list[tuple[str, str, str, list[str], int]], limit: int, sp_name: str) -> list[StateBenchExample]:
            sub = cands[:limit]
            enc_p = tok.encode_batch([r[2] for r in sub])
            enc_c = tok.encode_batch([c for r in sub for c in r[3]])
            out: list[StateBenchExample] = []
            for bi, (sid, seid, pfx, ch, lbl) in enumerate(sub):
                p_raw = enc_p[bi].ids
                p_pad = left_pad_to_block(p_raw)
                c_raw_list = [[SEP_ID] + enc_c[bi * 5 + ci].ids for ci in range(5)]
                c_pads = tuple(left_pad_to_block(cr) for cr in c_raw_list)
                txt_h = _sha256_bytes((pfx + "\n" + "\n".join(ch)).encode("utf-8"))
                split_insts[sp_name].add(sid)
                split_ex_ids[sp_name].add(seid)
                split_hashes[sp_name].add(txt_h)
                out.append(
                    StateBenchExample(
                        config=cfg,
                        family=family,
                        complexity=complexity,
                        split=sp_name,
                        source_instance_id=sid,
                        source_example_id=seid,
                        prefix_ids=p_pad,
                        choices_ids=c_pads,
                        label=lbl,
                        raw_prefix_len=len(p_raw),
                        raw_max_choice_len=max(len(cr) for cr in c_raw_list),
                    )
                )
            return out

        te4_ex = _encode_hi_list(cand_4x, sb_test_4x_per_cfg, "test_4x")

        # 3. test_16x (from test__tokens_8k + test__tokens_16k, odd hash bucket)
        cand_16x: list[tuple[str, str, str, list[str], int]] = []
        for sp in ("test__tokens_16k", "test__tokens_8k"):
            files = sorted(glob.glob(str(sb_base / cfg / f"{sp}*.parquet")))
            for fn in files:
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
                    if _bucket_hi(sid) == 1:
                        cand_16x.append((str(sid), str(seid), str(pfx), [str(c) for c in ch], int(lbl)))
        cand_16x.sort(key=lambda r: (r[0], r[1]))
        te16_ex = _encode_hi_list(cand_16x, sb_test_16x_per_cfg, "test_16x")

        splits["train"].extend(tr_ex)
        splits["val"].extend(va_ex)
        splits["test_1x"].extend(te1_ex)
        splits["test_4x"].extend(te4_ex)
        splits["test_16x"].extend(te16_ex)

        per_cfg_counts[cfg] = {
            "train": len(tr_ex),
            "val": len(va_ex),
            "test_1x": len(te1_ex),
            "test_4x": len(te4_ex),
            "test_16x": len(te16_ex),
        }

    # Strict disjointness assertions across ALL splits
    sp_names = list(splits.keys())
    for i in range(len(sp_names)):
        for j in range(i + 1, len(sp_names)):
            a, b = sp_names[i], sp_names[j]
            ov_inst = len(split_insts[a] & split_insts[b])
            ov_ex = len(split_ex_ids[a] & split_ex_ids[b])
            ov_h = len(split_hashes[a] & split_hashes[b])
            assert ov_inst == 0, f"StateBench shared source_instance_id between {a} and {b}: {ov_inst}"
            assert ov_ex == 0, f"StateBench shared source_example_id between {a} and {b}: {ov_ex}"
            assert ov_h == 0, f"StateBench shared text hash between {a} and {b}: {ov_h}"

    max_tr = max(len(ex.prefix_ids) + max(len(c) for c in ex.choices_ids) for ex in splits["train"])
    max_va = max(len(ex.prefix_ids) + max(len(c) for c in ex.choices_ids) for ex in splits["val"])
    max_t1 = max(len(ex.prefix_ids) + max(len(c) for c in ex.choices_ids) for ex in splits["test_1x"])
    max_t4 = max(len(ex.prefix_ids) + max(len(c) for c in ex.choices_ids) for ex in splits["test_4x"])
    max_t16 = max(len(ex.prefix_ids) + max(len(c) for c in ex.choices_ids) for ex in splits["test_16x"])
    assert max_tr <= MAX_TRAIN_SEQ_LEN and max_va <= MAX_TRAIN_SEQ_LEN and max_t1 <= MAX_TRAIN_SEQ_LEN

    meta = {
        "counts": {k: len(v) for k, v in splits.items()},
        "per_config": per_cfg_counts,
        "max_bpe_len": {
            "train": max_tr,
            "val": max_va,
            "test_1x": max_t1,
            "test_4x": max_t4,
            "test_16x": max_t16,
        },
        "overlap_instance_ids": 0,
        "overlap_example_ids": 0,
        "overlap_text_hashes": 0,
    }
    return splits, meta


def _load_babilong(
    root: Path,
    tok: Tokenizer,
    bb_train_per_task: int = 1500,
    bb_val_per_task: int = 200,
) -> tuple[dict[str, Any], dict[str, Any]]:
    train_exs: list[BabilongExample] = []
    val_exs: list[BabilongExample] = []
    test_by_len: dict[str, list[BabilongExample]] = {lt: [] for lt in BABILONG_TEST_LENGTHS}

    tr_va_hashes: set[str] = set()
    tr_va_128: set[str] = set()

    per_task_counts: dict[str, dict[str, int]] = {}
    for task in BABILONG_TASKS:
        p_tr = root / "babilong-train-5k-samples" / "data" / task / "0k.json"
        raw_tr = json.loads(p_tr.read_text(encoding="utf-8"))
        need = bb_train_per_task + bb_val_per_task
        kept: list[BabilongExample] = []
        chunk_sz = 512
        for off in range(0, len(raw_tr), chunk_sz):
            if len(kept) >= need:
                break
            chunk = raw_tr[off : off + chunk_sz]
            enc_inp = tok.encode_batch([str(x["input"]) for x in chunk])
            enc_q = tok.encode_batch([str(x["question"]) for x in chunk])
            for bi, item in enumerate(chunk):
                if len(kept) >= need:
                    break
                inp = str(item["input"])
                q = str(item["question"])
                tgt = str(item["target"]).strip()
                if tgt not in ROOM_TO_IDX:
                    raise ValueError(f"Unknown BABILong target {tgt!r} in {p_tr}")
                ids_raw = enc_inp[bi].ids + [SEP_ID] + enc_q[bi].ids
                ids_pad = left_pad_to_block(ids_raw)
                if len(ids_pad) > MAX_TRAIN_SEQ_LEN:
                    continue
                kept.append(
                    BabilongExample(
                        task=task,
                        length_tag="0k",
                        split="",
                        input_ids=ids_pad,
                        label=ROOM_TO_IDX[tgt],
                        raw_len=len(ids_raw),
                    )
                )
                full_s = inp + "\n" + q
                tr_va_hashes.add(_sha256_bytes(full_s.encode("utf-8")))
                for i in range(0, max(0, len(full_s) - 127), 32):
                    tr_va_128.add(full_s[i : i + 128])

        assert len(kept) == need, (
            f"Insufficient <=512 examples for BABILong {task}: got {len(kept)}"
        )
        tr_sub = [
            BabilongExample(e.task, e.length_tag, "train", e.input_ids, e.label, e.raw_len)
            for e in kept[:bb_train_per_task]
        ]
        va_sub = [
            BabilongExample(e.task, e.length_tag, "val", e.input_ids, e.label, e.raw_len)
            for e in kept[bb_train_per_task:]
        ]
        train_exs.extend(tr_sub)
        val_exs.extend(va_sub)

        t_cnt: dict[str, int] = {"train": len(tr_sub), "val": len(va_sub)}
        for lt in BABILONG_TEST_LENGTHS:
            p_te = root / "babilong" / "data" / task / f"{lt}.json"
            raw_te = json.loads(p_te.read_text(encoding="utf-8"))
            inps = [str(item["input"]) for item in raw_te]
            qs = [str(item["question"]) for item in raw_te]
            enc_inp = tok.encode_batch(inps)
            enc_q = tok.encode_batch(qs)
            for bi, item in enumerate(raw_te):
                inp, q = inps[bi], qs[bi]
                tgt = str(item["target"]).strip()
                if tgt not in ROOM_TO_IDX:
                    raise ValueError(f"Unknown BABILong target {tgt!r} in {p_te}")
                full_s = inp + "\n" + q
                if _sha256_bytes(full_s.encode("utf-8")) in tr_va_hashes:
                    raise AssertionError(f"BABILong train/val vs test hash overlap in {task}/{lt}")
                for i in range(0, max(0, len(full_s) - 127), 64):
                    if full_s[i : i + 128] in tr_va_128:
                        raise AssertionError(f"BABILong train/val vs test 128-char overlap in {task}/{lt}")
                ids_raw = enc_inp[bi].ids + [SEP_ID] + enc_q[bi].ids
                ids_pad = left_pad_to_block(ids_raw)
                test_by_len[lt].append(
                    BabilongExample(
                        task=task,
                        length_tag=lt,
                        split=f"test_{lt}",
                        input_ids=ids_pad,
                        label=ROOM_TO_IDX[tgt],
                        raw_len=len(ids_raw),
                    )
                )
            t_cnt[f"test_{lt}"] = len(raw_te)
        per_task_counts[task] = t_cnt

    max_tr = max(len(e.input_ids) for e in train_exs)
    max_va = max(len(e.input_ids) for e in val_exs)
    assert max_tr <= MAX_TRAIN_SEQ_LEN and max_va <= MAX_TRAIN_SEQ_LEN

    max_test = {lt: max(len(e.input_ids) for e in test_by_len[lt]) for lt in BABILONG_TEST_LENGTHS}
    data = {
        "train": train_exs,
        "val": val_exs,
        "test": test_by_len,
    }
    meta = {
        "counts": {
            "train": len(train_exs),
            "val": len(val_exs),
            **{f"test_{lt}": len(test_by_len[lt]) for lt in BABILONG_TEST_LENGTHS},
        },
        "per_task": per_task_counts,
        "max_bpe_len": {
            "train": max_tr,
            "val": max_va,
            **{f"test_{lt}": max_test[lt] for lt in BABILONG_TEST_LENGTHS},
        },
        "overlap_hashes": 0,
        "overlap_128char": 0,
    }
    return data, meta


def load_v1_19_datasets(gates: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify staged manifest, build/load frozen BPE tokenizer, and load StateBench + BABILong splits."""
    root = Path(gates["v119_dataset_dir"]) if gates and "v119_dataset_dir" in gates else DEFAULT_DATASET_DIR
    integrity = verify_dataset_integrity(root)
    tok_path = root / "tokenizer_1_19.json"
    if not tok_path.exists():
        hi_insts = _collect_hi_instances(root / "state-bench" / "data")
        tok, tok_sha256 = _build_or_load_tokenizer(root, hi_insts)
    else:
        tok, tok_sha256 = _build_or_load_tokenizer(root, set())
        hi_insts = None

    sb_tr = int(gates.get("sb_train_per_cfg", 230)) if gates else 230
    sb_va = int(gates.get("sb_val_per_cfg", 50)) if gates else 50
    sb_t1 = int(gates.get("sb_test_1x_per_cfg", 50)) if gates else 50
    sb_t4 = int(gates.get("sb_test_4x_per_cfg", 50)) if gates else 50
    sb_t16 = int(gates.get("sb_test_16x_per_cfg", 50)) if gates else 50
    bb_tr = int(gates.get("bb_train_per_task", 1500)) if gates else 1500
    bb_va = int(gates.get("bb_val_per_task", 200)) if gates else 200

    cache_key = (
        f"{integrity['manifest_sha256']}:{tok_sha256}:"
        f"{sb_tr}:{sb_va}:{sb_t1}:{sb_t4}:{sb_t16}:{bb_tr}:{bb_va}"
    )
    cache_path = root / "encoded_cache_1_19.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("cache_key") == cache_key:
            cached["integrity"] = integrity
            cached["tokenizer"] = tok
            cached["tokenizer_path"] = str(tok_path)
            return cached

    if hi_insts is None:
        hi_insts = _collect_hi_instances(root / "state-bench" / "data")

    sb_splits, sb_meta = _load_statebench(
        root,
        tok,
        hi_insts,
        sb_train_per_cfg=sb_tr,
        sb_val_per_cfg=sb_va,
        sb_test_1x_per_cfg=sb_t1,
        sb_test_4x_per_cfg=sb_t4,
        sb_test_16x_per_cfg=sb_t16,
    )
    bb_splits, bb_meta = _load_babilong(
        root,
        tok,
        bb_train_per_task=bb_tr,
        bb_val_per_task=bb_va,
    )

    room_token_patterns: dict[int, list[list[int]]] = {}
    for idx, room in enumerate(ROOMS):
        p1 = tok.encode(room).ids
        p2 = tok.encode(" " + room).ids
        room_token_patterns[idx] = [p1] if p1 == p2 else [p1, p2]

    out = {
        "cache_key": cache_key,
        "integrity": integrity,
        "tokenizer_path": str(tok_path),
        "tokenizer_sha256": tok_sha256,
        "tokenizer_vocab_size": int(tok.get_vocab_size()),
        "room_token_patterns": room_token_patterns,
        "statebench": sb_splits,
        "statebench_meta": sb_meta,
        "babilong": bb_splits,
        "babilong_meta": bb_meta,
    }
    torch.save(out, cache_path)
    out["tokenizer"] = tok
    return out


def collate_babilong_batch(
    examples: list[BabilongExample],
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad a batch of BABILong sequences (each multiple of 8) -> (input_ids [B, T_tok], labels [B])."""
    max_len = max(len(e.input_ids) for e in examples)
    assert max_len % BLOCK_SIZE == 0
    arr = np.zeros((len(examples), max_len), dtype=np.int64)
    lbl = np.empty((len(examples),), dtype=np.int64)
    for i, ex in enumerate(examples):
        n = len(ex.input_ids)
        arr[i, max_len - n :] = ex.input_ids
        lbl[i] = ex.label
    return torch.from_numpy(arr).to(device), torch.from_numpy(lbl).to(device)


def collate_statebench_batch(
    examples: list[StateBenchExample],
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Left-pad StateBench prefixes and 5 choices -> (prefix_ids [B, T_pfx], choices_ids [B, 5, T_ch], labels [B])."""
    b = len(examples)
    max_p = max(len(e.prefix_ids) for e in examples)
    max_c = max(len(c) for e in examples for c in e.choices_ids)
    assert max_p % BLOCK_SIZE == 0 and max_c % BLOCK_SIZE == 0
    p_arr = np.zeros((b, max_p), dtype=np.int64)
    c_arr = np.zeros((b, 5, max_c), dtype=np.int64)
    lbl = np.empty((b,), dtype=np.int64)
    for i, ex in enumerate(examples):
        np_i = len(ex.prefix_ids)
        p_arr[i, max_p - np_i :] = ex.prefix_ids
        for ci, c_ids in enumerate(ex.choices_ids):
            nc = len(c_ids)
            c_arr[i, ci, max_c - nc :] = c_ids
        lbl[i] = ex.label
    return (
        torch.from_numpy(p_arr).to(device),
        torch.from_numpy(c_arr).to(device),
        torch.from_numpy(lbl).to(device),
    )
