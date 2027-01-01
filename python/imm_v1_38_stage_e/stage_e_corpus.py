"""Stage E Corpus, 16,384-BPE Tokenizer, and Offline E2 Zero-Shot Benchmarks.

All operations run strictly CPU-only and preserve 0 train/val/test/E2 contamination.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Iterator

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from imm_v1_38_stage_e import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    SIGNED_BY_MODEL,
    SPECIAL_TOKENS_E,
    UNK_ID,
    VOCAB_SIZE_E,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PUBLIC_STAGE_E_DIR = REPO_ROOT / "public" / "data" / "v1_38_stage_e"
DEFAULT_STAGE_E_CORPUS_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")
DEFAULT_E2_DIR = DEFAULT_STAGE_E_CORPUS_DIR / "benchmarks_e2"
DEFAULT_TOKENIZER_PUBLIC_PATH = PUBLIC_STAGE_E_DIR / "tokenizer_1_38_bpe16k.json"
DEFAULT_TOKENIZER_DATA_PATH = DEFAULT_STAGE_E_CORPUS_DIR / "tokenizer_1_38_bpe16k.json"
DEFAULT_ROUNDTRIP_PATH = PUBLIC_STAGE_E_DIR / "tokenizer_16k_roundtrip.json"

MIXTURE_WEIGHTS: dict[str, float] = {
    "web_edu": 0.55,
    "code": 0.20,
    "math_logic": 0.15,
    "dialogue": 0.10,
}

_WS_RE = re.compile(r"\s+")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def normalize_for_decontam(text: str) -> str:
    return _WS_RE.sub(" ", text.lower()).strip()


def _hash_ngram(words: tuple[str, ...]) -> bytes:
    joined = "\x1f".join(words).encode("utf-8", errors="ignore")
    return hashlib.blake2b(joined, digest_size=8).digest()


class DecontamIndex:
    """Fast O(L) 13-gram + 4-gram-indexed exact-sentence decontamination index."""

    def __init__(self) -> None:
        self.ngrams_13: set[bytes] = set()
        self.exact_by_prefix4: dict[bytes, list[str]] = {}
        self.exact_count: int = 0

    def add_text(self, text: str) -> None:
        norm = normalize_for_decontam(text)
        if not norm:
            return
        words = norm.split(" ")
        if len(words) >= 13:
            for i in range(len(words) - 12):
                self.ngrams_13.add(_hash_ngram(tuple(words[i : i + 13])))
        if len(norm) >= 24 and len(words) >= 4:
            k4 = _hash_ngram(tuple(words[:4]))
            bucket = self.exact_by_prefix4.get(k4)
            if bucket is None:
                self.exact_by_prefix4[k4] = [norm]
                self.exact_count += 1
            elif norm not in bucket:
                bucket.append(norm)
                self.exact_count += 1

    def is_contaminated(self, text: str) -> bool:
        norm = normalize_for_decontam(text)
        if not norm:
            return False
        words = norm.split(" ")
        n = len(words)
        if n >= 4 and self.exact_by_prefix4:
            for i in range(n - 3):
                k4 = _hash_ngram(tuple(words[i : i + 4]))
                cands = self.exact_by_prefix4.get(k4)
                if cands is not None:
                    for sent in cands:
                        if sent in norm:
                            return True
        if n >= 13 and self.ngrams_13:
            for i in range(n - 12):
                if _hash_ngram(tuple(words[i : i + 13])) in self.ngrams_13:
                    return True
        return False


def stage_e2_benchmarks(e2_dir: Path = DEFAULT_E2_DIR) -> dict[str, Any]:
    """Download and SHA-lock offline E2 zero-shot benchmarks (BLiMP, LAMBADA, PIQA, ARC-Easy)."""
    from datasets import get_dataset_config_names, load_dataset

    e2_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. BLiMP: all 67 grammatical minimal-pair paradigms
    blimp_configs = sorted(get_dataset_config_names("nyu-mll/blimp"))
    if len(blimp_configs) != 67:
        raise RuntimeError(f"Expected 67 BLiMP paradigms, got {len(blimp_configs)}")
    blimp_path = e2_dir / "blimp.jsonl"
    blimp_count = 0
    blimp_paradigm_counts: dict[str, int] = {}
    with blimp_path.open("w", encoding="utf-8") as fh:
        for cfg in blimp_configs:
            ds = load_dataset("nyu-mll/blimp", cfg, split="train")
            p_cnt = 0
            for row in ds:
                rec = {
                    "paradigm": cfg,
                    "sentence_good": str(row["sentence_good"]),
                    "sentence_bad": str(row["sentence_bad"]),
                    "field": str(row.get("field", "")),
                    "linguistics_term": str(row.get("linguistics_term", "")),
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                p_cnt += 1
                blimp_count += 1
            blimp_paradigm_counts[cfg] = p_cnt

    # 2. LAMBADA: EleutherAI/lambada_openai (en, test)
    lambada_path = e2_dir / "lambada.jsonl"
    lambada_ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    lambada_count = 0
    with lambada_path.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(lambada_ds):
            rec = {"id": int(idx), "text": str(row["text"])}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            lambada_count += 1

    # 3. PIQA: baber/piqa (validation)
    piqa_path = e2_dir / "piqa.jsonl"
    piqa_ds = load_dataset("baber/piqa", split="validation")
    piqa_count = 0
    with piqa_path.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(piqa_ds):
            rec = {
                "id": int(idx),
                "goal": str(row["goal"]),
                "sol1": str(row["sol1"]),
                "sol2": str(row["sol2"]),
                "label": int(row["label"]),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            piqa_count += 1

    # 4. ARC-Easy: allenai/ai2_arc (ARC-Easy, test)
    arc_path = e2_dir / "arc_easy.jsonl"
    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    arc_count = 0
    with arc_path.open("w", encoding="utf-8") as fh:
        for row in arc_ds:
            choices = row["choices"]
            rec = {
                "id": str(row["id"]),
                "question": str(row["question"]),
                "choice_labels": [str(x) for x in choices["label"]],
                "choice_texts": [str(x) for x in choices["text"]],
                "answer_key": str(row["answerKey"]),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            arc_count += 1

    idx = build_e2_decontam_index(e2_dir)
    manifest = {
        "schema": "imm_v1_38_stage_e_e2_benchmarks_manifest_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "stage_wall_s": float(time.perf_counter() - t0),
        "e2_dir": str(e2_dir),
        "decontam_index": {
            "ngrams_13_count": int(len(idx.ngrams_13)),
            "exact_strings_count": int(idx.exact_count),
        },
        "benchmarks": {
            "blimp": {
                "source": "nyu-mll/blimp",
                "split": "train",
                "paradigm_count": int(len(blimp_configs)),
                "example_count": int(blimp_count),
                "paradigms": blimp_configs,
                "paradigm_counts": blimp_paradigm_counts,
                "file": "blimp.jsonl",
                "sha256": sha256_file(blimp_path),
                "bytes": int(blimp_path.stat().st_size),
            },
            "lambada": {
                "source": "EleutherAI/lambada_openai",
                "config": "en",
                "split": "test",
                "example_count": int(lambada_count),
                "file": "lambada.jsonl",
                "sha256": sha256_file(lambada_path),
                "bytes": int(lambada_path.stat().st_size),
            },
            "piqa": {
                "source": "baber/piqa",
                "split": "validation",
                "example_count": int(piqa_count),
                "file": "piqa.jsonl",
                "sha256": sha256_file(piqa_path),
                "bytes": int(piqa_path.stat().st_size),
            },
            "arc_easy": {
                "source": "allenai/ai2_arc",
                "config": "ARC-Easy",
                "split": "test",
                "example_count": int(arc_count),
                "file": "arc_easy.jsonl",
                "sha256": sha256_file(arc_path),
                "bytes": int(arc_path.stat().st_size),
            },
        },
    }
    atomic_write_json(e2_dir / "e2_benchmarks_manifest_sha256.json", manifest)
    atomic_write_json(PUBLIC_STAGE_E_DIR / "e2_benchmarks_manifest_sha256.json", manifest)
    return manifest


def build_e2_decontam_index(e2_dir: Path = DEFAULT_E2_DIR) -> DecontamIndex:
    """Load staged E2 benchmarks and construct the 13-gram + exact-sentence decontamination index."""
    idx = DecontamIndex()

    blimp_p = e2_dir / "blimp.jsonl"
    if blimp_p.exists():
        with blimp_p.open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                idx.add_text(r["sentence_good"])
                idx.add_text(r["sentence_bad"])

    lambada_p = e2_dir / "lambada.jsonl"
    if lambada_p.exists():
        with lambada_p.open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                idx.add_text(r["text"])

    piqa_p = e2_dir / "piqa.jsonl"
    if piqa_p.exists():
        with piqa_p.open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                idx.add_text(r["goal"])
                idx.add_text(r["sol1"])
                idx.add_text(r["sol2"])
                idx.add_text(f"{r['goal']} {r['sol1']}")
                idx.add_text(f"{r['goal']} {r['sol2']}")

    arc_p = e2_dir / "arc_easy.jsonl"
    if arc_p.exists():
        with arc_p.open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                idx.add_text(r["question"])
                for ct in r["choice_texts"]:
                    idx.add_text(ct)
                    idx.add_text(f"{r['question']} {ct}")

    return idx


def _format_web_edu_row(row: dict[str, Any]) -> str:
    txt = str(row.get("text", "") or "").strip()
    return txt


def _format_code_csn_row(row: dict[str, Any]) -> str:
    code = str(row.get("code", "") or "").rstrip()
    if not code:
        return ""
    doc = str(row.get("docstring", "") or "").strip()
    if doc:
        return f"<CODE>\n# {doc}\n{code}"
    return f"<CODE>\n{code}"


def _format_code_inst_row(row: dict[str, Any]) -> str:
    inst = str(row.get("instruction", "") or "").strip()
    inp = str(row.get("input", "") or "").strip()
    out = str(row.get("output", "") or "").rstrip()
    if not out:
        return ""
    prompt = f"{inst}\n{inp}".strip() if inp else inst
    return f"<USER>{prompt}\n<ASST><CODE>\n{out}"


def _format_math_openmath_row(row: dict[str, Any]) -> str:
    prob = str(row.get("problem", "") or "").strip()
    sol = str(row.get("generated_solution", "") or "").strip()
    ans = str(row.get("expected_answer", "") or "").strip()
    if not prob or not sol:
        return ""
    return f"<USER>{prob}\n<ASST><THOUGHT>{sol}</THOUGHT><ANS>{ans}</ANS>"


def _format_math_gsm8k_row(row: dict[str, Any]) -> str:
    q = str(row.get("question", "") or "").strip()
    a = str(row.get("answer", "") or "").strip()
    if not q or not a:
        return ""
    if "####" in a:
        parts = a.split("####")
        thought = parts[0].strip()
        final_ans = parts[-1].strip()
    else:
        thought = a
        final_ans = a
    return f"<USER>{q}\n<ASST><THOUGHT>{thought}</THOUGHT><ANS>{final_ans}</ANS>"


def _format_dialogue_ultrachat_row(row: dict[str, Any]) -> str:
    msgs = row.get("messages") or []
    if not msgs:
        return ""
    parts: list[str] = []
    for m in msgs:
        role = str(m.get("role", "") or "").lower()
        content = str(m.get("content", "") or "").strip()
        if not content:
            continue
        if role == "user":
            parts.append(f"<USER>{content}")
        elif role == "assistant":
            parts.append(f"<ASST>{content}")
        elif role == "system":
            parts.append(f"<SYS>{content}")
    return "\n".join(parts)


def _domain_stream(domain: str) -> Iterator[str]:
    from datasets import load_dataset

    if domain == "web_edu":
        ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
        for row in ds:
            txt = _format_web_edu_row(row)
            if len(txt) >= 120:
                yield txt
    elif domain == "code":
        ds1 = load_dataset("Nan-Do/code-search-net-python", split="train", streaming=True)
        for row in ds1:
            txt = _format_code_csn_row(row)
            if len(txt) >= 60:
                yield txt
        ds2 = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
        for row in ds2:
            txt = _format_code_inst_row(row)
            if len(txt) >= 60:
                yield txt
    elif domain == "math_logic":
        ds_g = load_dataset("openai/gsm8k", "main", split="train", streaming=True)
        for row in ds_g:
            txt = _format_math_gsm8k_row(row)
            if len(txt) >= 40:
                yield txt
        ds_m = load_dataset("nvidia/OpenMathInstruct-2", split="train", streaming=True)
        for row in ds_m:
            txt = _format_math_openmath_row(row)
            if len(txt) >= 60:
                yield txt
    elif domain == "dialogue":
        ds_d = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        for row in ds_d:
            txt = _format_dialogue_ultrachat_row(row)
            if len(txt) >= 80:
                yield txt
    else:
        raise ValueError(f"Unknown domain: {domain!r}")


ROUNDTRIP_TEST_CASES: list[dict[str, str]] = [
    {
        "name": "python_indented_function",
        "text": (
            "def binary_search(arr: list[int], target: int) -> int:\n"
            "    \"\"\"Return index of target or -1.\"\"\"\n"
            "    lo, hi = 0, len(arr) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        elif arr[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n"
        ),
    },
    {
        "name": "tabs_and_four_spaces",
        "text": (
            "class Router:\n"
            "\tdef dispatch(self, cmd: str) -> dict:\n"
            "\t    if cmd == 'run':\n"
            "\t        return {'ok': True, 'code': 0}\n"
            "        return {'ok': False}\n"
        ),
    },
    {
        "name": "json_tool_schema",
        "text": (
            '<TOOL>{"name": "python_exec", "description": "Execute snippet", '
            '"parameters": {"type": "object", "properties": {"code": {"type": "string"}, '
            '"timeout_s": {"type": "number", "default": 2.0}}, "required": ["code"]}}</TOOL>'
        ),
    },
    {
        "name": "multi_turn_chat_scratchpad",
        "text": (
            "<SYS>You are a precise systems assistant.<EOS>"
            "<USER>Compute 17 * 24 and write a Python helper.<EOS>"
            "<ASST><THOUGHT>17 * 20 = 340, 17 * 4 = 68, 340 + 68 = 408.</THOUGHT>"
            "<ANS>408</ANS>\n<CODE>\ndef mul(a: int, b: int) -> int:\n    return a * b\n<EOS>"
        ),
    },
    {
        "name": "unicode_math_and_whitespace",
        "text": "  ∑_{i=1}^n α_i · x_i → π — café  \n\ttrailing_tab\t  ",
    },
]


def verify_tokenizer_roundtrip(
    tokenizer_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH,
    receipt_path: Path | None = DEFAULT_ROUNDTRIP_PATH,
) -> dict[str, Any]:
    """Verify exact special token IDs and 100% lossless decode(encode(src)) == src."""
    tok = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = int(tok.get_vocab_size())
    special_ids = {s: tok.token_to_id(s) for s in SPECIAL_TOKENS_E}

    id_checks = (
        vocab_size == VOCAB_SIZE_E
        and special_ids.get("<PAD>") == PAD_ID
        and special_ids.get("<BOS>") == BOS_ID
        and special_ids.get("<EOS>") == EOS_ID
        and special_ids.get("<UNK>") == UNK_ID
    )

    case_results: list[dict[str, Any]] = []
    all_rt_ok = True
    for case in ROUNDTRIP_TEST_CASES:
        src = case["text"]
        enc = tok.encode(src)
        dec = tok.decode(enc.ids, skip_special_tokens=False)
        ok = dec == src
        unk_cnt = sum(1 for tid in enc.ids if tid == UNK_ID)
        all_rt_ok = all_rt_ok and ok and (unk_cnt == 0)
        case_results.append(
            {
                "name": case["name"],
                "passed": bool(ok and unk_cnt == 0),
                "char_len": len(src),
                "token_len": len(enc.ids),
                "unk_count": int(unk_cnt),
            }
        )

    receipt = {
        "schema": "imm_v1_38_stage_e_tokenizer_roundtrip_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "vocab_size": vocab_size,
        "special_token_ids": special_ids,
        "special_id_checks_passed": bool(id_checks),
        "all_roundtrips_passed": bool(id_checks and all_rt_ok),
        "cases": case_results,
    }
    if receipt_path is not None:
        atomic_write_json(receipt_path, receipt)
    return receipt


def train_stage_e_bpe16k_tokenizer(
    e2_dir: Path = DEFAULT_E2_DIR,
    public_tok_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH,
    data_tok_path: Path = DEFAULT_TOKENIZER_DATA_PATH,
    roundtrip_path: Path = DEFAULT_ROUNDTRIP_PATH,
    target_chars_per_domain: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Train deterministic 16,384 Byte-Level BPE tokenizer on decontaminated Stage E mixture."""
    if target_chars_per_domain is None:
        target_chars_per_domain = {
            "web_edu": 11_000_000,
            "code": 4_000_000,
            "math_logic": 3_000_000,
            "dialogue": 2_000_000,
        }

    idx = build_e2_decontam_index(e2_dir)
    train_texts: list[str] = []
    for dom, char_budget in target_chars_per_domain.items():
        collected = 0
        for txt in _domain_stream(dom):
            if idx.is_contaminated(txt):
                continue
            train_texts.append(txt)
            collected += len(txt)
            if collected >= int(char_budget):
                break

    tok = Tokenizer(models.BPE(unk_token="<UNK>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE_E,
        special_tokens=list(SPECIAL_TOKENS_E),
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(train_texts, trainer=trainer)

    public_tok_path.parent.mkdir(parents=True, exist_ok=True)
    data_tok_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(public_tok_path))
    data_tok_path.write_bytes(public_tok_path.read_bytes())

    receipt = verify_tokenizer_roundtrip(public_tok_path, roundtrip_path)
    if not receipt["all_roundtrips_passed"]:
        raise RuntimeError(f"Tokenizer 16K roundtrip failed: {receipt}")
    return receipt


def _encode_doc_batch(tok: Tokenizer, docs: list[str]) -> list[list[int]]:
    encs = tok.encode_batch(docs)
    out: list[list[int]] = []
    for enc in encs:
        ids = enc.ids
        if len(ids) > 0 and ids[-1] == EOS_ID:
            out.append([BOS_ID] + ids)
        else:
            out.append([BOS_ID] + ids + [EOS_ID])
    return out


def stage_e1_corpus(
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    tok_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH,
    train_tokens_target: int = 208_000_000,
    val_tokens_target: int = 2_000_000,
    test_tokens_per_domain: int = 500_000,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Stream, decontaminate against E2 & heldout splits, and pack uint16 .bin shards."""
    t0 = time.perf_counter()
    corpus_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(tok_path))
    if int(tok.get_vocab_size()) != VOCAB_SIZE_E:
        raise RuntimeError(f"Expected vocab {VOCAB_SIZE_E}, got {tok.get_vocab_size()}")

    e2_idx = build_e2_decontam_index(e2_dir)
    heldout_idx = DecontamIndex()
    heldout_doc_hashes: set[str] = set()

    # Exact token targets per domain for train, val, test
    test_map = {
        "web_edu": "test_web_edu.bin",
        "code": "test_code.bin",
        "math_logic": "test_math.bin",
        "dialogue": "test_chat.bin",
    }

    streams = {dom: _domain_stream(dom) for dom in MIXTURE_WEIGHTS}
    e2_hits_dropped = 0
    heldout_hits_dropped = 0

    def _next_clean_batch(dom: str, batch_size: int = 128, check_heldout: bool = True) -> list[str]:
        nonlocal e2_hits_dropped, heldout_hits_dropped
        batch: list[str] = []
        st = streams[dom]
        while len(batch) < batch_size:
            txt = next(st)
            h = sha256_text(txt)
            if check_heldout and h in heldout_doc_hashes:
                heldout_hits_dropped += 1
                continue
            if e2_idx.is_contaminated(txt):
                e2_hits_dropped += 1
                continue
            if check_heldout and heldout_idx.is_contaminated(txt):
                heldout_hits_dropped += 1
                continue
            batch.append(txt)
        return batch

    # 1. Pack per-domain test shards FIRST (so heldout_idx excludes them from train & val)
    test_stats: dict[str, Any] = {}
    for dom, fname in test_map.items():
        toks: list[int] = []
        docs_used = 0
        while len(toks) < int(test_tokens_per_domain):
            docs = _next_clean_batch(dom, batch_size=64, check_heldout=True)
            ids_list = _encode_doc_batch(tok, docs)
            for txt, ids in zip(docs, ids_list):
                h = sha256_text(txt)
                if h in heldout_doc_hashes:
                    continue
                heldout_doc_hashes.add(h)
                heldout_idx.add_text(txt)
                toks.extend(ids)
                docs_used += 1
                if len(toks) >= int(test_tokens_per_domain):
                    break
        arr = np.asarray(toks, dtype=np.uint16)
        out_p = corpus_dir / fname
        arr.tofile(out_p)
        test_stats[dom] = {
            "file": fname,
            "tokens": int(arr.size),
            "docs": int(docs_used),
            "sha256": sha256_file(out_p),
            "bytes": int(out_p.stat().st_size),
        }

    # 2. Pack mixed val.bin (55/20/15/10)
    val_toks: list[int] = []
    val_dom_toks: dict[str, int] = {dom: 0 for dom in MIXTURE_WEIGHTS}
    for dom, w in MIXTURE_WEIGHTS.items():
        dom_target = int(float(val_tokens_target) * float(w) + 0.5)
        while val_dom_toks[dom] < dom_target:
            docs = _next_clean_batch(dom, batch_size=64, check_heldout=True)
            ids_list = _encode_doc_batch(tok, docs)
            for txt, ids in zip(docs, ids_list):
                h = sha256_text(txt)
                if h in heldout_doc_hashes:
                    continue
                heldout_doc_hashes.add(h)
                heldout_idx.add_text(txt)
                val_toks.extend(ids)
                val_dom_toks[dom] += len(ids)
                if val_dom_toks[dom] >= dom_target:
                    break
    val_arr = np.asarray(val_toks, dtype=np.uint16)
    val_p = corpus_dir / "val.bin"
    val_arr.tofile(val_p)

    # 3. Stream & interleave train.bin cleanly to >= train_tokens_target
    train_p = corpus_dir / "train.bin"
    rng = random.Random(int(seed))
    train_dom_targets = {
        dom: int(float(train_tokens_target) * float(w) + 0.5) for dom, w in MIXTURE_WEIGHTS.items()
    }
    train_dom_done: dict[str, int] = {dom: 0 for dom in MIXTURE_WEIGHTS}
    train_dom_docs: dict[str, int] = {dom: 0 for dom in MIXTURE_WEIGHTS}
    total_train_tokens = 0

    domains_list = list(MIXTURE_WEIGHTS.keys())
    weights_list = [MIXTURE_WEIGHTS[d] for d in domains_list]
    buf_docs: dict[str, list[list[int]]] = {d: [] for d in domains_list}

    with train_p.open("wb") as fh:
        pending_u16: list[int] = []
        while any(train_dom_done[d] < train_dom_targets[d] for d in domains_list):
            # Pick a domain proportional to mixture weights among incomplete domains
            active = [(d, w) for d, w in zip(domains_list, weights_list) if train_dom_done[d] < train_dom_targets[d]]
            tot_w = sum(w for _, w in active)
            r = rng.random() * tot_w
            acc = 0.0
            chosen_dom = active[-1][0]
            for d, w in active:
                acc += w
                if r <= acc:
                    chosen_dom = d
                    break

            if not buf_docs[chosen_dom]:
                docs = _next_clean_batch(chosen_dom, batch_size=256, check_heldout=True)
                buf_docs[chosen_dom] = _encode_doc_batch(tok, docs)

            ids = buf_docs[chosen_dom].pop()
            pending_u16.extend(ids)
            train_dom_done[chosen_dom] += len(ids)
            train_dom_docs[chosen_dom] += 1
            total_train_tokens += len(ids)

            if len(pending_u16) >= 262_144:
                np.asarray(pending_u16, dtype=np.uint16).tofile(fh)
                pending_u16.clear()
                if total_train_tokens % 20_000_000 < 300_000:
                    print(
                        f"[E1 pack] total={total_train_tokens:,}/{train_tokens_target:,} "
                        f"done={train_dom_done} wall={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )

        if pending_u16:
            np.asarray(pending_u16, dtype=np.uint16).tofile(fh)
            pending_u16.clear()

    for gen in streams.values():
        try:
            gen.close()
        except Exception:
            pass
    streams.clear()
    gc.collect()

    # Post-pack audit directly on serialized .bin shards against E2
    audit = verify_corpus_decontamination(corpus_dir=corpus_dir, e2_dir=e2_dir, tok_path=tok_path)
    if audit["contamination_hits"] != 0:
        raise RuntimeError(f"Post-pack decontamination audit failed: {audit}")

    total_bytes = sum(p.stat().st_size for p in corpus_dir.rglob("*") if p.is_file())
    disk_gb = float(total_bytes / (1024.0**3))
    if disk_gb >= 20.0:
        raise RuntimeError(f"Disk cap exceeded: {disk_gb:.3f} GB >= 20.0 GB")

    manifest = {
        "schema": "imm_v1_38_stage_e_corpus_manifest_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "pack_wall_s": float(time.perf_counter() - t0),
        "corpus_dir": str(corpus_dir),
        "tokenizer_sha256": sha256_file(tok_path),
        "vocab_size": VOCAB_SIZE_E,
        "mixture_weights_target": MIXTURE_WEIGHTS,
        "mixture_tokens_actual": train_dom_done,
        "mixture_fractions_actual": {
            d: float(train_dom_done[d] / float(total_train_tokens)) for d in domains_list
        },
        "train_docs_per_domain": train_dom_docs,
        "decontamination": {
            "e2_hits_dropped_during_stream": int(e2_hits_dropped),
            "heldout_hits_dropped_during_stream": int(heldout_hits_dropped),
            "post_pack_contamination_hits": int(audit["contamination_hits"]),
            "post_pack_windows_checked": int(audit["windows_checked"]),
        },
        "disk_usage_bytes": int(total_bytes),
        "disk_usage_gb": float(disk_gb),
        "splits": {
            "train": {
                "file": "train.bin",
                "tokens": int(total_train_tokens),
                "sha256": sha256_file(train_p),
                "bytes": int(train_p.stat().st_size),
            },
            "val": {
                "file": "val.bin",
                "tokens": int(val_arr.size),
                "domain_tokens": val_dom_toks,
                "sha256": sha256_file(val_p),
                "bytes": int(val_p.stat().st_size),
            },
            "test": test_stats,
        },
    }
    atomic_write_json(corpus_dir / "stage_e_corpus_manifest_sha256.json", manifest)
    atomic_write_json(PUBLIC_STAGE_E_DIR / "stage_e_corpus_manifest_sha256.json", manifest)
    return manifest


def verify_corpus_decontamination(
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    tok_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH,
    max_train_windows: int = 2048,
    window_tokens: int = 2048,
) -> dict[str, Any]:
    """Decode packed .bin shards and verify 0 13-gram/exact-sentence hits against E2 benchmarks."""
    tok = Tokenizer.from_file(str(tok_path))
    e2_idx = build_e2_decontam_index(e2_dir)

    hits = 0
    windows_checked = 0
    shard_names = ["val.bin", "test_web_edu.bin", "test_code.bin", "test_math.bin", "test_chat.bin"]
    for sname in shard_names:
        sp = corpus_dir / sname
        if not sp.exists():
            continue
        mm = np.memmap(sp, dtype=np.uint16, mode="r")
        for start in range(0, int(mm.size), window_tokens):
            chunk = [int(x) for x in mm[start : start + window_tokens]]
            txt = tok.decode(chunk, skip_special_tokens=True)
            if e2_idx.is_contaminated(txt):
                hits += 1
            windows_checked += 1

    train_p = corpus_dir / "train.bin"
    if train_p.exists():
        mm = np.memmap(train_p, dtype=np.uint16, mode="r")
        n_tok = int(mm.size)
        n_win = n_tok // window_tokens
        stride = 1 if n_win <= max_train_windows else (n_win // max_train_windows)
        for wi in range(0, n_win, stride):
            start = wi * window_tokens
            chunk = [int(x) for x in mm[start : start + window_tokens]]
            txt = tok.decode(chunk, skip_special_tokens=True)
            if e2_idx.is_contaminated(txt):
                hits += 1
            windows_checked += 1

    return {
        "contamination_hits": int(hits),
        "windows_checked": int(windows_checked),
        "passed": hits == 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage E Corpus, 16K BPE, and Offline E2 Benchmark Stager")
    parser.add_argument("--stage-e2", action="store_true", help="Download and lock offline E2 benchmarks")
    parser.add_argument("--train-tokenizer", action="store_true", help="Train and verify 16,384 ByteLevel BPE")
    parser.add_argument("--stage-e1", action="store_true", help="Stream, decontaminate, and pack E1 mixture corpus")
    parser.add_argument("--all", action="store_true", help="Run E2 staging, BPE training, and E1 packing in order")
    parser.add_argument("--train-tokens", type=int, default=208_000_000)
    args = parser.parse_args()

    if args.all or args.stage_e2:
        m_e2 = stage_e2_benchmarks()
        print("E2 staged:", {k: v["example_count"] for k, v in m_e2["benchmarks"].items()}, flush=True)
    if args.all or args.train_tokenizer:
        rt = train_stage_e_bpe16k_tokenizer()
        print("Tokenizer 16K roundtrip:", rt["all_roundtrips_passed"], "sha:", rt["tokenizer_sha256"][:16], flush=True)
    if args.all or args.stage_e1:
        m_e1 = stage_e1_corpus(train_tokens_target=int(args.train_tokens))
        print(
            f"E1 corpus packed: train={m_e1['splits']['train']['tokens']:,} "
            f"val={m_e1['splits']['val']['tokens']:,} disk={m_e1['disk_usage_gb']:.3f}GB",
            flush=True,
        )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
