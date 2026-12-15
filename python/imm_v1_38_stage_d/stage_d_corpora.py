"""Stage SHA-256-locked Chat & Code Corpora on /data for IMM v1.38 Stage D."""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from imm_v1_19_ext.datasets_1_19 import DEFAULT_DATASET_DIR
from imm_v1_38_stage_d import SIGNED_BY_MODEL
from imm_v1_38_stage_d.code_sandbox import run_python_in_sandbox
from imm_v1_38_stage_d.tokenizer_codec import StageDTokenizerCodec

PG19_CORPUS_DIR = Path("/data/imm_v1_38_pg19_corpus")
HF_HUB_DIR = Path("/data/huggingface/hub")
CHAT_CORPUS_DIR = Path("/data/imm_v1_38_stage_d_chat_corpus")
CODE_CORPUS_DIR = Path("/data/imm_v1_38_stage_d_code_corpus")

# Strictly disjoint entity pools per split for zero synthetic prompt overlap
_SPLIT_ENTITIES: dict[str, tuple[str, ...]] = {
    "train": ("Alice", "Bob", "Clara", "David", "Elena", "Frank", "Grace", "Henry"),
    "val": ("Iris", "Julian", "Kira", "Liam", "Maya", "Noah"),
    "test": ("Owen", "Priya", "Quinn", "Rosa", "Soren", "Tessa"),
}
_SPLIT_PLACES: dict[str, tuple[str, ...]] = {
    "train": ("atelier", "conservatory", "observatory", "pavilion", "scriptorium", "rotunda"),
    "val": ("archive", "courtyard", "gallery", "lighthouse", "veranda", "workshop"),
    "test": ("belfry", "cloister", "greenhouse", "library", "solarium", "terrace"),
}
_SYSTEM_RULES: dict[str, list[tuple[str, str, str]]] = {
    "train": [
        ("tag_alpha", "Begin every assistant message with '[ALPHA] '.", "[ALPHA] "),
        ("tag_beta", "Begin every assistant message with '[BETA] '.", "[BETA] "),
        ("end_ok", "End every assistant message with ' [OK]'.", " [OK]"),
    ],
    "val": [
        ("tag_val", "Begin every assistant message with '[VAL-NODE] '.", "[VAL-NODE] "),
        ("end_done", "End every assistant message with ' [VERIFIED]'.", " [VERIFIED]"),
    ],
    "test": [
        ("tag_sys", "Begin every assistant message with '[IMM-OK] '.", "[IMM-OK] "),
        ("end_sig", "End every assistant message with ' [DONE]'.", " [DONE]"),
    ],
}
_SPLIT_TOOLS: dict[str, tuple[str, ...]] = {
    "train": ("lookup_ledger", "update_vault", "route_dispatch"),
    "val": ("query_index", "patch_beacon", "shift_relay"),
    "test": ("fetch_manifest", "write_capsule", "bridge_sector"),
}
_SPLIT_NUM_BASES: dict[str, int] = {"train": 10, "val": 50, "test": 80}
_SPLIT_BOOL_VARS: dict[str, tuple[str, str, str]] = {
    "train": ("alpha", "beta", "gamma"),
    "val": ("delta", "eps", "zeta"),
    "test": ("eta", "theta", "iota"),
}


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            blk = fh.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _ast_canonical_hash(code_src: str) -> str:
    tree = ast.parse(code_src, mode="exec")
    return _sha256_text(ast.dump(tree, annotate_fields=True, include_attributes=False))


def _load_pg19_memmap(split: str) -> np.memmap:
    p = PG19_CORPUS_DIR / f"pg19_{split}.bin"
    if not p.exists():
        raise FileNotFoundError(f"Missing PG-19 split memmap: {p}")
    return np.memmap(p, dtype=np.uint16, mode="r")


def _sample_pg19_passage(mm: np.memmap, tok: Tokenizer, rng: random.Random, n_tokens: int) -> str:
    max_off = int(mm.shape[0]) - int(n_tokens) - 16
    off = rng.randint(0, max(0, max_off))
    ids = [int(x) for x in mm[off : off + int(n_tokens)] if int(x) >= 4]
    text = tok.decode(ids).strip()
    return text if text else "The quiet archive held centuries of manuscripts."


def _load_dolly_by_split() -> dict[str, list[dict[str, str]]]:
    splits: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    candidates = list((HF_HUB_DIR / "datasets--databricks--databricks-dolly-15k").rglob("*.jsonl"))
    if not candidates:
        return splits
    seen_instr: set[str] = set()
    for line in candidates[0].read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        instr = str(row.get("instruction", "")).strip()
        resp = str(row.get("response", "")).strip()
        ctx = str(row.get("context", "")).strip()
        if not instr or not resp or len(instr) > 512 or len(resp) > 768:
            continue
        key = _sha256_text(instr.lower())
        if key in seen_instr:
            continue
        seen_instr.add(key)
        bucket = int(key[:8], 16) % 10
        sp = "train" if bucket < 8 else ("val" if bucket == 8 else "test")
        splits[sp].append({"instruction": instr, "context": ctx, "response": resp, "category": str(row.get("category", "dolly"))})
    return splits


def _build_pg19_grounded_dialogue(
    split: str,
    idx: int,
    mm: np.memmap,
    tok: Tokenizer,
    rng: random.Random,
    ctx_tokens: int,
) -> dict[str, Any]:
    passage = _sample_pg19_passage(mm, tok, rng, ctx_tokens)
    words = [w.strip(".,;:!?\"'()") for w in passage.split() if len(w.strip(".,;:!?\"'()")) >= 5]
    anchor_word = words[min(len(words) - 1, len(words) // 3)] if words else "manuscript"
    tail_word = words[min(len(words) - 1, (2 * len(words)) // 3)] if words else "archive"
    sentences = [s.strip() for s in passage.split(".") if len(s.strip()) >= 20]
    first_sent = sentences[0] if sentences else passage[:120]
    turns = [
        {"role": "system", "content": "Answer reading questions concisely using only details from the provided passage."},
        {"role": "user", "content": f"Passage ({split}#{idx}):\n{passage}\n\nQuestion 1: What key term appears early in this passage?"},
        {"role": "assistant", "content": f"An early key term in the passage is '{anchor_word}', appearing in context: \"{first_sent[:120]}\"."},
        {"role": "user", "content": "Question 2: Name another substantive term from later in the passage."},
        {"role": "assistant", "content": f"A later substantive term in the passage is '{tail_word}'."},
    ]
    return {
        "id": f"chat_{split}_pg19_{idx:05d}",
        "split": split,
        "category": "pg19_long_grounded",
        "ctx_tokens_target": int(ctx_tokens),
        "provenance": f"emozilla/pg19:{split}",
        "turns": turns,
    }


def _build_dolly_multiturn(split: str, idx: int, d_rows: list[dict[str, str]], rng: random.Random) -> dict[str, Any]:
    r1 = d_rows[(idx * 2) % len(d_rows)]
    r2 = d_rows[(idx * 2 + 1) % len(d_rows)]
    u1 = f"{r1['instruction']}\nContext: {r1['context']}" if r1["context"] else r1["instruction"]
    u2 = f"Follow-up question: {r2['instruction']}"
    turns = [
        {"role": "system", "content": "Provide accurate, direct multi-turn answers."},
        {"role": "user", "content": u1},
        {"role": "assistant", "content": r1["response"]},
        {"role": "user", "content": u2},
        {"role": "assistant", "content": r2["response"]},
    ]
    return {
        "id": f"chat_{split}_dolly_{idx:05d}",
        "split": split,
        "category": "conversational_dolly_multiturn",
        "ctx_tokens_target": 256,
        "provenance": f"databricks/databricks-dolly-15k:{split}",
        "turns": turns,
    }


def _build_fact_overwrite_dialogue(
    split: str,
    idx: int,
    n_turns: int,
    mm: np.memmap,
    tok: Tokenizer,
    rng: random.Random,
    use_sys_rule: bool = False,
    sharded_constraints: bool = False,
) -> dict[str, Any]:
    entities = _SPLIT_ENTITIES[split]
    places = _SPLIT_PLACES[split]
    target_ent = entities[idx % len(entities)]
    other_ent = entities[(idx + 1) % len(entities)]
    init_place = places[idx % len(places)]
    final_place = places[(idx + 2) % len(places)]
    other_place = places[(idx + 3) % len(places)]

    sys_rule = _SYSTEM_RULES[split][idx % len(_SYSTEM_RULES[split])] if use_sys_rule else None
    sys_msg = sys_rule[1] if sys_rule else "Track entity locations and constraints accurately across turns."

    def _fmt(ans: str) -> str:
        if sys_rule is None:
            return ans
        if sys_rule[0].startswith("tag_"):
            return sys_rule[2] + ans
        return ans + sys_rule[2]

    turns: list[dict[str, str]] = [{"role": "system", "content": sys_msg}]
    turns.append({"role": "user", "content": f"Record fact: {target_ent} is currently at the {init_place}."})
    turns.append({"role": "assistant", "content": _fmt(f"Noted: {target_ent} is at the {init_place}.")})

    if sharded_constraints:
        turns.append({"role": "user", "content": "Constraint 1: Keep final answer under 12 words."})
        turns.append({"role": "assistant", "content": _fmt("Understood, under 12 words.")})
        turns.append({"role": "user", "content": f"Constraint 2: Include the token '{final_place}' verbatim."})
        turns.append({"role": "assistant", "content": _fmt(f"Understood, will include '{final_place}'.")})

    turns.append({"role": "user", "content": f"Update: {target_ent} moved from the {init_place} to the {final_place}."})
    turns.append({"role": "assistant", "content": _fmt(f"Updated: {target_ent} is now at the {final_place}.")})
    turns.append({"role": "user", "content": f"Also note: {other_ent} arrived at the {other_place}."})
    turns.append({"role": "assistant", "content": _fmt(f"Noted: {other_ent} is at the {other_place}.")})

    while len([t for t in turns if t["role"] == "user"]) < max(4, n_turns - 1):
        distractor = _sample_pg19_passage(mm, tok, rng, 64)
        turns.append({"role": "user", "content": f"Archival excerpt: {distractor[:160]}. Acknowledge receipt."})
        turns.append({"role": "assistant", "content": _fmt("Acknowledged.")})

    turns.append({"role": "user", "content": f"Final query: Where is {target_ent} now?"})
    turns.append({"role": "assistant", "content": _fmt(f"{target_ent} is at the {final_place}.")})

    cat = "system_adherence" if use_sys_rule else ("sharded_constraints" if sharded_constraints else "fact_overwrite_multiturn")
    return {
        "id": f"chat_{split}_{cat}_{idx:05d}",
        "split": split,
        "category": cat,
        "n_user_turns": sum(1 for t in turns if t["role"] == "user"),
        "expected_entity": target_ent,
        "expected_location": final_place,
        "system_rule": sys_rule[0] if sys_rule else None,
        "system_marker": sys_rule[2] if sys_rule else None,
        "provenance": f"deterministic_state_dialogue+{split}_pg19",
        "turns": turns,
    }


def _build_cot_scratchpad_dialogue(split: str, idx: int) -> dict[str, Any]:
    """Build split-disjoint [THINK]...[/THINK] [ANS]... chain-of-thought SFT example."""
    base = _SPLIT_NUM_BASES[split]
    kind = idx % 3
    if kind == 0:
        a = base + (idx % 17)
        b = 2 + (idx % 5)
        c = 3 + (idx % 4)
        d = 1 + (idx % 7)
        s1 = a + b
        s2 = s1 * c
        ans = s2 - d
        u_msg = f"Compute ({a} + {b}) * {c} - {d}. Show reasoning inside [THINK] ... [/THINK] before [ANS]."
        a_msg = f"[THINK] {a} + {b} = {s1}; {s1} * {c} = {s2}; {s2} - {d} = {ans}. [/THINK] [ANS] {ans}"
    elif kind == 1:
        vp, vq, vr = _SPLIT_BOOL_VARS[split]
        p = (idx % 2) == 0
        q = ((idx // 2) % 2) == 1
        r = ((idx // 4) % 2) == 0
        pq = p and q
        nr = not r
        ans_b = pq or nr
        u_msg = (
            f"Given {vp}={p}, {vq}={q}, {vr}={r}, evaluate (({vp} AND {vq}) OR (NOT {vr})). "
            "Think step by step in [THINK] ... [/THINK] then give [ANS]."
        )
        a_msg = f"[THINK] ({p} AND {q}) = {pq}; NOT {r} = {nr}; {pq} OR {nr} = {ans_b}. [/THINK] [ANS] {ans_b}"
    else:
        s0 = base + (idx % 13)
        dx = 2 + (idx % 6)
        my = 2 + ((idx // 2) % 3)
        dz = 1 + (idx % 5)
        s1 = s0 + dx
        s2 = s1 * my
        ans = s2 - dz
        u_msg = f"State starts at {s0}. Apply +{dx}, then *{my}, then -{dz}. Use [THINK] ... [/THINK] and [ANS]."
        a_msg = f"[THINK] start={s0}; +{dx}->{s1}; *{my}->{s2}; -{dz}->{ans}. [/THINK] [ANS] {ans}"

    turns = [
        {"role": "system", "content": "Reason inside [THINK] ... [/THINK] and output final value after [ANS]."},
        {"role": "user", "content": u_msg},
        {"role": "assistant", "content": a_msg},
    ]
    return {
        "id": f"chat_{split}_cot_{idx:05d}",
        "split": split,
        "category": "cot_scratchpad",
        "provenance": f"deterministic_cot_d6c:{split}",
        "turns": turns,
    }


def _build_json_tool_dialogue(split: str, idx: int) -> dict[str, Any]:
    """Build split-disjoint multi-turn structured JSON tool-call SFT example."""
    tools = _SPLIT_TOOLS[split]
    entities = _SPLIT_ENTITIES[split]
    places = _SPLIT_PLACES[split]
    tool_name = tools[idx % len(tools)]
    ent = entities[idx % len(entities)]
    place = places[(idx + 1) % len(places)]
    prio = _SPLIT_NUM_BASES[split] + (idx % 19)
    payload = json.dumps({"tool": tool_name, "args": {"entity": ent, "target": place, "priority": prio}})
    turns = [
        {"role": "system", "content": "Respond with a valid JSON object containing keys 'tool' and 'args'."},
        {"role": "user", "content": f"Context: entity={ent}, target={place}, priority={prio}. Acknowledge parameters."},
        {"role": "assistant", "content": f"Parameters noted for {ent}."},
        {"role": "user", "content": f"Emit JSON tool call for '{tool_name}' using the recorded entity, target, and priority."},
        {"role": "assistant", "content": payload},
    ]
    return {
        "id": f"chat_{split}_json_{idx:05d}",
        "split": split,
        "category": "json_tool_call",
        "provenance": f"deterministic_json_tool_d6c:{split}",
        "turns": turns,
    }


def build_chat_corpus(
    out_dir: Path = CHAT_CORPUS_DIR,
    train_n: int = 800,
    val_n: int = 120,
    test_n: int = 120,
) -> dict[str, Any]:
    """Build & SHA-256 lock Stage D multi-turn Chat Corpus on /data."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(DEFAULT_DATASET_DIR / "tokenizer_1_19.json"))
    codec = StageDTokenizerCodec()
    dolly_splits = _load_dolly_by_split()

    split_specs = [("train", train_n, 1001), ("val", val_n, 2002), ("test", test_n, 3003)]
    prompt_hashes_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_stats: dict[str, Any] = {}

    for split, total_n, seed in split_specs:
        rng = random.Random(seed)
        mm = _load_pg19_memmap(split)
        n_cot_json = max(12, total_n // 10)
        n_conv_long = int(round(0.60 * total_n))
        n_state = total_n - n_conv_long - n_cot_json
        n_long_pg = max(12, n_conv_long // 5)
        n_dolly = n_conv_long - n_long_pg

        rows: list[dict[str, Any]] = []
        pg_lengths = (2048, 4096, 8192, 16384)
        for i in range(n_long_pg):
            ctx_len = pg_lengths[i % len(pg_lengths)]
            rows.append(_build_pg19_grounded_dialogue(split, i, mm, tok, rng, ctx_len))
        d_pool = dolly_splits[split]
        for i in range(n_dolly):
            if d_pool and i < len(d_pool) * 2:
                rows.append(_build_dolly_multiturn(split, i, d_pool, rng))
            else:
                rows.append(_build_pg19_grounded_dialogue(split, n_long_pg + i, mm, tok, rng, 512))

        turn_choices = (8, 16, 32, 64)
        for i in range(n_state):
            nt = turn_choices[i % len(turn_choices)]
            mode = i % 3
            rows.append(
                _build_fact_overwrite_dialogue(
                    split,
                    i,
                    n_turns=nt,
                    mm=mm,
                    tok=tok,
                    rng=rng,
                    use_sys_rule=(mode == 1),
                    sharded_constraints=(mode == 2),
                )
            )
        n_cot = n_cot_json // 2
        n_json = n_cot_json - n_cot
        for i in range(n_cot):
            rows.append(_build_cot_scratchpad_dialogue(split, i))
        for i in range(n_json):
            rows.append(_build_json_tool_dialogue(split, i))
        rng.shuffle(rows)

        out_path = out_dir / f"{split}.jsonl"
        cat_counts: dict[str, int] = {}
        with out_path.open("w", encoding="utf-8") as fh:
            for item in rows:
                enc = codec.encode_chat_turns(item["turns"])
                assert any(enc["assistant_only_loss_mask"]), f"Empty assistant mask in {item['id']}"
                prompt_text = "\n".join(f"{t['role']}:{t['content']}" for t in item["turns"])
                ph = _sha256_text(prompt_text)
                item["prompt_sha256"] = ph
                item["n_tokens"] = len(enc["full_ids"])
                item["n_assistant_tokens"] = int(sum(1 for m in enc["assistant_only_loss_mask"] if m))
                prompt_hashes_by_split[split].add(ph)
                cat = str(item["category"])
                cat_counts[cat] = cat_counts.get(cat, 0) + 1
                fh.write(json.dumps(item) + "\n")

        split_stats[split] = {
            "file": out_path.name,
            "sha256": _sha256_file(out_path),
            "n_examples": len(rows),
            "categories": cat_counts,
        }

    ov_tv = len(prompt_hashes_by_split["train"] & prompt_hashes_by_split["val"])
    ov_tt = len(prompt_hashes_by_split["train"] & prompt_hashes_by_split["test"])
    ov_vt = len(prompt_hashes_by_split["val"] & prompt_hashes_by_split["test"])
    assert ov_tv == 0 and ov_tt == 0 and ov_vt == 0, f"Chat split overlap: {(ov_tv, ov_tt, ov_vt)}"

    manifest = {
        "schema": "imm_v1_38_stage_d_chat_corpus_manifest_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": {
            "pg19_corpus_dir": str(PG19_CORPUS_DIR),
            "dolly_local_cache_used": any(len(v) > 0 for v in dolly_splits.values()),
            "note": "60% multi-turn conversational + PG-19 2k..16k reading comprehension (disjoint PG-19 splits + hash-partitioned Dolly-15k), 30% 8..64-turn fact-overwrite / sharded constraints / system-prompt adherence with disjoint entity/place pools, 10% split-disjoint CoT scratchpad ([THINK]...[/THINK] [ANS]) & JSON tool-call formatting.",
        },
        "zero_split_overlap_verified": True,
        "split_overlap_counts": {"train_val": ov_tv, "train_test": ov_tt, "val_test": ov_vt},
        "splits": split_stats,
    }
    man_path = out_dir / "chat_corpus_manifest_sha256.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _curated_code_tasks_by_split() -> dict[str, list[dict[str, Any]]]:
    """Strictly split-disjoint curated algorithmic, stateful class, bug-fix, and REPL refactor tasks."""
    tasks: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    # Parametric algorithmic families partitioned strictly by split (modulus/op disjointness)
    for k in range(1, 25):
        fn = f"sum_multiples_k{k}"
        tasks["train"].append(
            {
                "id": f"cur_train_alg_{k:03d}",
                "category": "curated_stdlib_algo",
                "prompt": f"Write a Python function `{fn}(n: int) -> int` returning the sum of integers in `[0, n)` divisible by `{k}`.",
                "solution": f"def {fn}(n: int) -> int:\n    return sum(x for x in range(n) if x % {k} == 0)\n",
                "tests": f"assert {fn}(0) == 0\nassert {fn}({k * 3 + 1}) == {k + 2 * k + 3 * k}\n",
            }
        )
    for idx_v, k in enumerate(range(25, 35), start=1):
        fn = f"count_filtered_k{k}"
        tasks["val"].append(
            {
                "id": f"cur_val_alg_{idx_v:03d}",
                "category": "curated_stdlib_algo",
                "prompt": f"Write a Python function `{fn}(nums: list[int]) -> int` counting elements strictly greater than `{k}`.",
                "solution": f"def {fn}(nums: list[int]) -> int:\n    return sum(1 for x in nums if x > {k})\n",
                "tests": f"assert {fn}([]) == 0\nassert {fn}([{k}, {k + 1}, {k + 5}]) == 2\n",
            }
        )
    for idx_t, k in enumerate(range(35, 45), start=1):
        fn = f"clipped_prefix_k{k}"
        tasks["test"].append(
            {
                "id": f"cur_test_alg_{idx_t:03d}",
                "category": "curated_stdlib_algo",
                "prompt": f"Write a Python function `{fn}(nums: list[int]) -> list[int]` returning elements up to the first occurrence of `{k}` (exclusive).",
                "solution": f"def {fn}(nums: list[int]) -> list[int]:\n    out = []\n    for x in nums:\n        if x == {k}:\n            break\n        out.append(x)\n    return out\n",
                "tests": f"assert {fn}([1, 2, {k}, 9]) == [1, 2]\nassert {fn}([{k}]) == []\n",
            }
        )

    # Stateful classes, bug-fix patches, and multi-turn REPL refactorings (disjoint across splits)
    tasks["train"].extend(
        [
            {
                "id": "cur_train_class_001",
                "category": "stateful_class",
                "prompt": "Implement class `RingWindow(cap: int)` with `push(val: int) -> None` and `mean() -> float` maintaining at most `cap` recent integers.",
                "solution": "class RingWindow:\n    def __init__(self, cap: int) -> None:\n        self.cap = cap\n        self.buf: list[int] = []\n\n    def push(self, val: int) -> None:\n        self.buf.append(val)\n        if len(self.buf) > self.cap:\n            self.buf.pop(0)\n\n    def mean(self) -> float:\n        return sum(self.buf) / len(self.buf) if self.buf else 0.0\n",
                "tests": "rw = RingWindow(2)\nrw.push(2)\nrw.push(4)\nrw.push(6)\nassert rw.mean() == 5.0\n",
            },
            {
                "id": "cur_train_bugfix_001",
                "category": "bug_fix_patch",
                "prompt": "Fix the off-by-one bug in:\ndef binary_find(arr, target):\n    lo, hi = 0, len(arr)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid\n        else:\n            hi = mid\n    return -1\n",
                "solution": "def binary_find(arr, target):\n    lo, hi = 0, len(arr)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return -1\n",
                "tests": "assert binary_find([1, 3, 5, 7], 5) == 2\nassert binary_find([1, 3, 5, 7], 4) == -1\n",
            },
            {
                "id": "cur_train_repl_001",
                "category": "repl_refactor",
                "prompt": "Turn 1: Write `normalize_ws(s)` collapsing spaces.\nTurn 2: Refactor `normalize_ws(s, lower=False)` to optionally lowercase output.",
                "solution": "def normalize_ws(s: str, lower: bool = False) -> str:\n    out = ' '.join(s.split())\n    return out.lower() if lower else out\n",
                "tests": "assert normalize_ws('  A   b  ') == 'A b'\nassert normalize_ws('  A   b  ', lower=True) == 'a b'\n",
            },
        ]
    )
    tasks["val"].extend(
        [
            {
                "id": "cur_val_class_001",
                "category": "stateful_class",
                "prompt": "Implement class `VersionedKV()` with `set(k, v)`, `get(k)`, and `rollback(k)` reverting `k` to its previous value (or None).",
                "solution": "class VersionedKV:\n    def __init__(self) -> None:\n        self.hist: dict[str, list] = {}\n\n    def set(self, k: str, v) -> None:\n        self.hist.setdefault(k, []).append(v)\n\n    def get(self, k: str):\n        vals = self.hist.get(k, [])\n        return vals[-1] if vals else None\n\n    def rollback(self, k: str) -> None:\n        vals = self.hist.get(k, [])\n        if vals:\n            vals.pop()\n",
                "tests": "kv = VersionedKV()\nkv.set('a', 1)\nkv.set('a', 2)\nkv.rollback('a')\nassert kv.get('a') == 1\nkv.rollback('a')\nassert kv.get('a') is None\n",
            },
            {
                "id": "cur_val_bugfix_001",
                "category": "bug_fix_patch",
                "prompt": "Fix the bug in `merge_sorted(a, b)` where trailing elements from `b` are dropped:\ndef merge_sorted(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    return out + a[i:]\n",
                "solution": "def merge_sorted(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n        else:\n            out.append(b[j])\n            j += 1\n    return out + a[i:] + b[j:]\n",
                "tests": "assert merge_sorted([1, 4], [2, 3, 5]) == [1, 2, 3, 4, 5]\n",
            },
        ]
    )
    tasks["test"].extend(
        [
            {
                "id": "cur_test_class_001",
                "category": "stateful_class",
                "prompt": "Implement class `TokenBucket(cap: int, rate: int)` with `refill()` adding `rate` capped at `cap`, and `consume(n: int) -> bool`.",
                "solution": "class TokenBucket:\n    def __init__(self, cap: int, rate: int) -> None:\n        self.cap = cap\n        self.rate = rate\n        self.tokens = cap\n\n    def refill(self) -> None:\n        self.tokens = min(self.cap, self.tokens + self.rate)\n\n    def consume(self, n: int) -> bool:\n        if self.tokens >= n:\n            self.tokens -= n\n            return True\n        return False\n",
                "tests": "tb = TokenBucket(5, 2)\nassert tb.consume(4) is True\nassert tb.consume(2) is False\ntb.refill()\nassert tb.consume(3) is True\n",
            },
            {
                "id": "cur_test_bugfix_001",
                "category": "bug_fix_patch",
                "prompt": "Fix the bug in `rle_encode(s)` which drops the final character run:\ndef rle_encode(s):\n    if not s: return []\n    out = []; prev = s[0]; cnt = 1\n    for ch in s[1:]:\n        if ch == prev: cnt += 1\n        else: out.append((prev, cnt)); prev = ch; cnt = 1\n    return out\n",
                "solution": "def rle_encode(s: str) -> list[tuple[str, int]]:\n    if not s:\n        return []\n    out = []\n    prev = s[0]\n    cnt = 1\n    for ch in s[1:]:\n        if ch == prev:\n            cnt += 1\n        else:\n            out.append((prev, cnt))\n            prev = ch\n            cnt = 1\n    out.append((prev, cnt))\n    return out\n",
                "tests": "assert rle_encode('aaabb') == [('a', 3), ('b', 2)]\nassert rle_encode('') == []\n",
            },
            {
                "id": "cur_test_repl_001",
                "category": "repl_refactor",
                "prompt": "Turn 1: Write `dot_prod(a, b)`.\nTurn 2: Add optional `scale=1.0` multiplier and raise `ValueError` on length mismatch.",
                "solution": "def dot_prod(a: list[float], b: list[float], scale: float = 1.0) -> float:\n    if len(a) != len(b):\n        raise ValueError('length mismatch')\n    return sum(x * y for x, y in zip(a, b)) * scale\n",
                "tests": "assert dot_prod([1, 2], [3, 4], scale=2.0) == 22.0\n",
            },
        ]
    )
    return tasks


def _load_mbpp_validated() -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    mbpp_train_parq = list((HF_HUB_DIR / "datasets--google-research-datasets--mbpp").rglob("train-*.parquet"))
    if not mbpp_train_parq:
        return out
    mbpp_dir = mbpp_train_parq[0].parent
    map_sp = {"train": "train", "validation": "val", "test": "test"}
    for pq_sp, sp in map_sp.items():
        tbl = pq.read_table(mbpp_dir / f"{pq_sp}-00000-of-00001.parquet")
        for row in tbl.to_pylist():
            code = str(row["code"]).replace("\r\n", "\n")
            setup = str(row.get("test_setup_code") or "").strip()
            tests_list = [str(t) for t in (row.get("test_list") or [])]
            tests_src = (setup + "\n" if setup else "") + "\n".join(tests_list)
            sb = run_python_in_sandbox(code, tests_src, timeout_s=1.5)
            if sb["ast_valid"] and sb["passed"] and not sb["security_blocked"]:
                out[sp].append(
                    {
                        "id": f"mbpp_{sp}_{row['task_id']}",
                        "category": "mbpp_python",
                        "provenance": f"google-research-datasets/mbpp:{pq_sp}",
                        "prompt": str(row["text"]).strip(),
                        "solution": code.strip() + "\n",
                        "tests": tests_src.strip() + "\n",
                    }
                )
    return out


def _load_humaneval_validated(limit: int = 80) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    he_parq = list((HF_HUB_DIR / "datasets--openai--openai_humaneval").rglob("*.parquet"))
    if not he_parq:
        return out
    tbl = pq.read_table(he_parq[0])
    for row in tbl.to_pylist():
        if len(out) >= limit:
            break
        prompt = str(row["prompt"]).replace("\r\n", "\n")
        sol = prompt + str(row["canonical_solution"]).replace("\r\n", "\n")
        entry = str(row["entry_point"])
        tests_src = str(row["test"]).replace("\r\n", "\n") + f"\ncheck({entry})\n"
        sb = run_python_in_sandbox(sol, tests_src, timeout_s=1.5)
        if sb["ast_valid"] and sb["passed"] and not sb["security_blocked"]:
            out.append(
                {
                    "id": f"humaneval_{row['task_id'].replace('/', '_')}",
                    "category": "humaneval_python",
                    "provenance": "openai/openai_humaneval:test",
                    "prompt": prompt.strip(),
                    "solution": sol.strip() + "\n",
                    "tests": tests_src.strip() + "\n",
                }
            )
    return out


def _build_code_p3_long_eval(n_items: int = 24) -> list[dict[str, Any]]:
    """Build 8..32-turn stateful Python API evolution tasks verified in sandbox."""
    items: list[dict[str, Any]] = []
    turn_counts = (8, 12, 16, 24, 32)
    for i in range(n_items):
        nt = turn_counts[i % len(turn_counts)]
        base_val = (i + 1) * 3
        delta_sum = base_val
        turns = [
            {"role": "system", "content": "Track stateful Python API evolution across turns and output valid Python."},
            {"role": "user", "content": f"Turn 1: Define class `Acc` starting at `self.total = {base_val}` with `get()`."},
            {"role": "assistant", "content": "Defined `Acc`."},
        ]
        ops: list[tuple[str, int]] = []
        for t in range(2, nt):
            if t % 3 == 0:
                turns.append({"role": "user", "content": f"Turn {t}: Add rule `scale = 2` or apply offset `+{t}`."})
                turns.append({"role": "assistant", "content": f"Recorded offset `+{t}`."})
                delta_sum += t
                ops.append(("add", t))
            elif t % 3 == 1:
                turns.append({"role": "user", "content": f"Turn {t}: Subtract `{1}` from running accumulator baseline."})
                turns.append({"role": "assistant", "content": "Subtracted 1."})
                delta_sum -= 1
                ops.append(("sub", 1))
            else:
                turns.append({"role": "user", "content": f"Turn {t}: Keep API signature `compute(x: int) -> int` returning `self.total + x`."})
                turns.append({"role": "assistant", "content": "Signature preserved."})

        turns.append({"role": "user", "content": f"Turn {nt}: Write final `class Acc` implementing `compute(self, x: int) -> int`."})
        sol = (
            "class Acc:\n"
            f"    def __init__(self) -> None:\n        self.total = {delta_sum}\n\n"
            "    def compute(self, x: int) -> int:\n        return self.total + x\n"
        )
        tests = f"a = Acc()\nassert a.compute(5) == {delta_sum + 5}\n"
        sb = run_python_in_sandbox(sol, tests, timeout_s=1.5)
        assert sb["ast_valid"] and sb["passed"], f"Code-P3-Long item {i} failed sandbox: {sb}"
        items.append(
            {
                "id": f"code_p3_long_{i:03d}",
                "n_turns": int(nt),
                "turns": turns,
                "solution": sol,
                "tests": tests,
                "expected_total": int(delta_sum),
            }
        )
    return items


def _build_pytrace_tokenlm_eval(n_items: int = 32) -> list[dict[str, Any]]:
    """Build bs=1 Python loop/branch/mutation execution trace tasks verified in sandbox."""
    items: list[dict[str, Any]] = []
    for i in range(n_items):
        limit = 3 + (i % 5)
        step = 1 + (i % 3)
        threshold = 2 + (i % 4)
        code = (
            f"acc = {i % 3}\n"
            f"for idx in range(0, {limit}, {step}):\n"
            f"    if idx >= {threshold}:\n"
            "        acc += idx * 2\n"
            "    else:\n"
            "        acc += 1\n"
        )
        ns: dict[str, Any] = {}
        exec(compile(code, "<pytrace>", "exec"), ns, ns)
        expected_acc = int(ns["acc"])
        tests = code + f"\nassert acc == {expected_acc}\n"
        sb = run_python_in_sandbox(code, f"assert acc == {expected_acc}\n", timeout_s=1.5)
        assert sb["ast_valid"] and sb["passed"], f"PyTrace item {i} failed sandbox: {sb}"
        items.append(
            {
                "id": f"pytrace_{i:03d}",
                "code": code,
                "expected_acc": expected_acc,
                "expected_str": f"acc = {expected_acc}",
                "tests": tests,
            }
        )
    return items


def build_code_corpus(out_dir: Path = CODE_CORPUS_DIR) -> dict[str, Any]:
    """Build & SHA-256 lock Stage D Python Code Corpus on /data with 100% sandbox validation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    codec = StageDTokenizerCodec()
    curated = _curated_code_tasks_by_split()
    mbpp = _load_mbpp_validated()
    humaneval = _load_humaneval_validated(limit=80)

    raw_by_split: dict[str, list[dict[str, Any]]] = {
        "train": curated["train"] + mbpp["train"],
        "val": curated["val"] + mbpp["val"],
        "test": curated["test"] + mbpp["test"] + humaneval,
    }

    seen_ast: set[str] = set()
    seen_prompt: set[str] = set()
    ast_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    prompt_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_stats: dict[str, Any] = {}

    for split in ("train", "val", "test"):
        kept: list[dict[str, Any]] = []
        cat_counts: dict[str, int] = {}
        for item in raw_by_split[split]:
            sb = run_python_in_sandbox(item["solution"], item["tests"], timeout_s=2.0)
            if not (sb["ast_valid"] and sb["passed"] and not sb["security_blocked"]):
                continue
            ah = _ast_canonical_hash(item["solution"])
            ph = _sha256_text(item["prompt"].strip())
            if ah in seen_ast or ph in seen_prompt:
                continue
            seen_ast.add(ah)
            seen_prompt.add(ph)
            ast_by_split[split].add(ah)
            prompt_by_split[split].add(ph)

            turns = [
                {"role": "system", "content": "Write clean, bug-free Python code passing all unit tests."},
                {"role": "user", "content": item["prompt"]},
                {"role": "assistant", "content": item["solution"]},
            ]
            enc = codec.encode_chat_turns(turns)
            assert any(enc["assistant_only_loss_mask"])
            rec = {
                "id": item["id"],
                "split": split,
                "category": item["category"],
                "provenance": item.get("provenance", "stage_d_curated"),
                "prompt": item["prompt"],
                "solution": item["solution"],
                "tests": item["tests"],
                "turns": turns,
                "ast_sha256": ah,
                "prompt_sha256": ph,
                "n_tokens": len(enc["full_ids"]),
                "sandbox_verified": True,
            }
            kept.append(rec)
            cat_counts[item["category"]] = cat_counts.get(item["category"], 0) + 1

        out_p = out_dir / f"{split}.jsonl"
        with out_p.open("w", encoding="utf-8") as fh:
            for rec in kept:
                fh.write(json.dumps(rec) + "\n")
        split_stats[split] = {
            "file": out_p.name,
            "sha256": _sha256_file(out_p),
            "n_examples": len(kept),
            "categories": cat_counts,
        }

    ov_ast_tv = len(ast_by_split["train"] & ast_by_split["val"])
    ov_ast_tt = len(ast_by_split["train"] & ast_by_split["test"])
    ov_ast_vt = len(ast_by_split["val"] & ast_by_split["test"])
    ov_pr_tv = len(prompt_by_split["train"] & prompt_by_split["val"])
    ov_pr_tt = len(prompt_by_split["train"] & prompt_by_split["test"])
    ov_pr_vt = len(prompt_by_split["val"] & prompt_by_split["test"])
    assert (ov_ast_tv, ov_ast_tt, ov_ast_vt, ov_pr_tv, ov_pr_tt, ov_pr_vt) == (0, 0, 0, 0, 0, 0)

    p3_long = _build_code_p3_long_eval(24)
    p3_path = out_dir / "code_p3_long_eval.jsonl"
    with p3_path.open("w", encoding="utf-8") as fh:
        for rec in p3_long:
            fh.write(json.dumps(rec) + "\n")

    pytrace = _build_pytrace_tokenlm_eval(32)
    pt_path = out_dir / "pytrace_tokenlm_eval.jsonl"
    with pt_path.open("w", encoding="utf-8") as fh:
        for rec in pytrace:
            fh.write(json.dumps(rec) + "\n")

    manifest = {
        "schema": "imm_v1_38_stage_d_code_corpus_manifest_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": {
            "mbpp_local_cache": len(mbpp["train"]) + len(mbpp["val"]) + len(mbpp["test"]),
            "humaneval_local_cache": len(humaneval),
            "curated_tasks": sum(len(v) for v in curated.values()),
            "all_solutions_sandbox_verified": True,
        },
        "zero_ast_and_prompt_overlap_verified": True,
        "overlap_counts": {
            "ast_train_val": ov_ast_tv,
            "ast_train_test": ov_ast_tt,
            "ast_val_test": ov_ast_vt,
            "prompt_train_val": ov_pr_tv,
            "prompt_train_test": ov_pr_tt,
            "prompt_val_test": ov_pr_vt,
        },
        "splits": split_stats,
        "eval_suites": {
            "code_p3_long_eval": {
                "file": p3_path.name,
                "sha256": _sha256_file(p3_path),
                "n_examples": len(p3_long),
            },
            "pytrace_tokenlm_eval": {
                "file": pt_path.name,
                "sha256": _sha256_file(pt_path),
                "n_examples": len(pytrace),
            },
        },
    }
    man_path = out_dir / "code_corpus_manifest_sha256.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    chat_man = build_chat_corpus()
    code_man = build_code_corpus()
    print(
        "STAGED CHAT:",
        {k: v["n_examples"] for k, v in chat_man["splits"].items()},
        "overlap=",
        chat_man["split_overlap_counts"],
    )
    print(
        "STAGED CODE:",
        {k: v["n_examples"] for k, v in code_man["splits"].items()},
        "evals=",
        {k: v["n_examples"] for k, v in code_man["eval_suites"].items()},
        "overlap=",
        code_man["overlap_counts"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
