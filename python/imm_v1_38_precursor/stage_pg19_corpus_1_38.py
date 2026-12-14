"""Stage genuine PG-19 corpus (emozilla/pg19) into /data/imm_v1_38_pg19_corpus/ as uint16 memmaps."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HOME", "/data/huggingface")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

from imm_v1_19_ext.datasets_1_19 import DEFAULT_DATASET_DIR, EOS_ID, VOCAB_SIZE

SIGNED_BY_MODEL = "Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)"
DEFAULT_OUT_DIR = Path("/data/imm_v1_38_pg19_corpus")
DEFAULT_PUBLIC_MANIFEST = (
    Path(__file__).resolve().parent.parent.parent
    / "public"
    / "data"
    / "v1_38_precursor"
    / "pg19_corpus_manifest_sha256.json"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _book_key(row: dict[str, Any]) -> tuple[str, str, str]:
    url = str(row.get("url") or "").strip()
    title = str(row.get("short_book_title") or "").strip()
    txt_sha = hashlib.sha256(str(row.get("text") or "").encode("utf-8")).hexdigest()
    return url, title, txt_sha


def _stream_tokenize_split(
    dataset_name: str,
    split_name: str,
    tok: Tokenizer,
    out_bin: Path,
    exclude_urls: set[str],
    exclude_hashes: set[str],
    target_tokens: int | None = None,
) -> dict[str, Any]:
    tmp_bin = out_bin.with_suffix(".bin.tmp")
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(dataset_name, split=split_name, streaming=True)

    urls_seen: set[str] = set()
    titles_seen: set[str] = set()
    hashes_seen: set[str] = set()
    n_books = 0
    n_skipped_overlap = 0
    n_tokens = 0
    t0 = time.perf_counter()

    with tmp_bin.open("wb") as fh:
        for row in ds:
            text = str(row.get("text") or "")
            if not text:
                continue
            url, title, txt_sha = _book_key(row)
            if (url and url in exclude_urls) or (txt_sha in exclude_hashes):
                n_skipped_overlap += 1
                continue
            if txt_sha in hashes_seen or (url and url in urls_seen):
                n_skipped_overlap += 1
                continue

            ids = tok.encode(text).ids
            if not ids:
                continue
            arr = np.empty(len(ids) + 1, dtype=np.uint16)
            arr[:-1] = ids
            arr[-1] = int(EOS_ID)
            assert int(arr.max()) < VOCAB_SIZE, f"Token id >= {VOCAB_SIZE}"
            fh.write(arr.tobytes())

            urls_seen.add(url)
            titles_seen.add(title)
            hashes_seen.add(txt_sha)
            n_books += 1
            n_tokens += int(arr.size)

            if n_books % 250 == 0:
                print(
                    f"[pg19:{split_name}] books={n_books} tokens={n_tokens:,} "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
            if target_tokens is not None and n_tokens >= int(target_tokens):
                break
        fh.flush()
        os.fsync(fh.fileno())

    os.replace(tmp_bin, out_bin)
    sha256 = _sha256_file(out_bin)
    return {
        "split": split_name,
        "bin_file": out_bin.name,
        "bin_bytes": int(out_bin.stat().st_size),
        "bin_sha256": sha256,
        "dtype": "uint16",
        "vocab_size": VOCAB_SIZE,
        "eos_id": int(EOS_ID),
        "n_books": int(n_books),
        "n_tokens": int(n_tokens),
        "n_skipped_overlap_or_dup": int(n_skipped_overlap),
        "urls": urls_seen,
        "hashes": hashes_seen,
        "wall_s": float(time.perf_counter() - t0),
    }


def stage_pg19_corpus(
    out_dir: Path = DEFAULT_OUT_DIR,
    public_manifest_path: Path = DEFAULT_PUBLIC_MANIFEST,
    dataset_name: str = "emozilla/pg19",
    target_train_tokens: int = 260_000_000,
    min_train_tokens: int = 200_000_000,
    min_val_tokens: int = 4_000_000,
    min_test_tokens: int = 4_000_000,
) -> dict[str, Any]:
    tok_path = DEFAULT_DATASET_DIR / "tokenizer_1_19.json"
    tok = Tokenizer.from_file(str(tok_path))
    tok_sha = _sha256_file(tok_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage validation and test first so train strictly excludes every held-out book
    val_rep = _stream_tokenize_split(
        dataset_name, "validation", tok, out_dir / "pg19_val.bin", set(), set(), target_tokens=None
    )
    assert val_rep["n_tokens"] >= min_val_tokens, f"val tokens {val_rep['n_tokens']} < {min_val_tokens}"

    test_rep = _stream_tokenize_split(
        dataset_name,
        "test",
        tok,
        out_dir / "pg19_test.bin",
        val_rep["urls"],
        val_rep["hashes"],
        target_tokens=None,
    )
    assert test_rep["n_tokens"] >= min_test_tokens, f"test tokens {test_rep['n_tokens']} < {min_test_tokens}"

    excl_urls = val_rep["urls"] | test_rep["urls"]
    excl_hashes = val_rep["hashes"] | test_rep["hashes"]
    tr_rep = _stream_tokenize_split(
        dataset_name,
        "train",
        tok,
        out_dir / "pg19_train.bin",
        excl_urls,
        excl_hashes,
        target_tokens=int(target_train_tokens),
    )
    assert tr_rep["n_tokens"] >= min_train_tokens, f"train tokens {tr_rep['n_tokens']} < {min_train_tokens}"

    overlap_tv = len(tr_rep["urls"] & val_rep["urls"]) + len(tr_rep["hashes"] & val_rep["hashes"])
    overlap_tt = len(tr_rep["urls"] & test_rep["urls"]) + len(tr_rep["hashes"] & test_rep["hashes"])
    overlap_vt = len(val_rep["urls"] & test_rep["urls"]) + len(val_rep["hashes"] & test_rep["hashes"])
    assert overlap_tv == 0 and overlap_tt == 0 and overlap_vt == 0

    def _clean(rep: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in rep.items() if k not in ("urls", "hashes")}

    manifest = {
        "schema": "imm_v1_38_pg19_corpus_manifest_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_dataset": dataset_name,
        "corpus_dir": str(out_dir),
        "tokenizer_file": tok_path.name,
        "tokenizer_sha256": tok_sha,
        "vocab_size": VOCAB_SIZE,
        "zero_book_overlap_verified": True,
        "overlap_counts": {
            "train_val": overlap_tv,
            "train_test": overlap_tt,
            "val_test": overlap_vt,
        },
        "splits": {
            "train": _clean(tr_rep),
            "val": _clean(val_rep),
            "test": _clean(test_rep),
        },
    }

    manifest_path = out_dir / "pg19_corpus_manifest_sha256.json"
    tmp_man = manifest_path.with_suffix(".json.tmp")
    tmp_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_man, manifest_path)

    public_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(manifest_path, public_manifest_path)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage genuine PG-19 corpus memmaps for IMM v1.38 Stage B")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--public-manifest", type=Path, default=DEFAULT_PUBLIC_MANIFEST)
    parser.add_argument("--dataset", default="emozilla/pg19")
    parser.add_argument("--target-train-tokens", type=int, default=260_000_000)
    args = parser.parse_args(argv)
    man = stage_pg19_corpus(
        out_dir=args.out_dir,
        public_manifest_path=args.public_manifest,
        dataset_name=args.dataset,
        target_train_tokens=args.target_train_tokens,
    )
    sp = man["splits"]
    print(
        f"PG-19 staged: train={sp['train']['n_tokens']:,} val={sp['val']['n_tokens']:,} "
        f"test={sp['test']['n_tokens']:,} overlap=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
