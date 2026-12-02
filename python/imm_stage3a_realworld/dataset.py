"""ProPara NAACL18 loader: JSONL instances, train-only vocab, held/seen slices."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_RAW = PACKAGE_DIR / "data" / "raw"

PAD, UNK, ENT, SEP = 0, 1, 2, 3
SPECIALS = ("<pad>", "<unk>", "<ent>", "<sep>")
VOCAB_CAP = 4000
MAX_LEN = 48
MAX_STEPS = 12

STATE_ABSENT = 0
STATE_UNKNOWN = 1
STATE_PRESENT = 2
STATE_NON_ENTITY = 3
STATE_MOD_FRAG = 4
N_STATE = 5

ACTION_NONE = 0
ACTION_CREATE = 1
ACTION_MOVE = 2
ACTION_DESTROY = 3
N_TRANS = 4
ACTION_TO_ID = {"NONE": 0, "CREATE": 1, "MOVE": 2, "DESTROY": 3}
ID_TO_ACTION = {v: k for k, v in ACTION_TO_ID.items()}

EXPECTED_SHA = {
    "gold-full-grids.v3.tsv": "8eff6e8fb066869d9d0c0fe18e3d994eb3078caa0a3a1be98f716e8a79dbe0aa",
    "propara.run1.train.json": "ef6823f340ff4d88526bd778f61d7778585007453d09a14d1e8aea4daf937941",
    "propara.run1.dev.json": "2d2e5d67410ae1c3da5b88d53afe41ed61bf69a3552de3a6ea66a99f85e865b9",
    "propara.run1.test.json": "31c2ca2d00af357ab0328045af1d55851518b6220d05bf6df232379d4de7a6e4",
}

# Function-word / modifier fragments used for MOD_FRAG spikes (train-vocab subset).
_MOD_FRAGGERS = (
    "the", "a", "an", "of", "to", "in", "on", "at", "by", "for", "with", "from",
    "and", "or", "into", "over", "under", "very", "then", "also", "as", "is", "are",
    "be", "been", "being", "this", "that", "these", "those", "its", "their",
)

SplitName = Literal["train", "dev", "test"]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_raw_dir(raw_dir: str | Path | None = None) -> Path:
    if raw_dir is not None:
        return Path(raw_dir)
    env = os.environ.get("IMM_STAGE3A_RAW")
    if env:
        return Path(env)
    if DEFAULT_RAW.is_dir():
        return DEFAULT_RAW
    alt = PACKAGE_DIR.parent.parent / "data" / "raw"
    if alt.is_dir():
        return alt
    return DEFAULT_RAW


def loc_to_state(loc: str) -> int:
    s = (loc or "").strip().lower()
    if s in ("", "-", "null", "dne", "none", "−"):
        return STATE_ABSENT
    if s in ("unk", "?", "unknown"):
        return STATE_UNKNOWN
    return STATE_PRESENT


def tokenize_words(text: str) -> list[str]:
    return [t for t in text.strip().lower().split() if t]


def parse_instance_line(line: str) -> dict[str, Any]:
    """Parse one JSONL row with instance string fields separated by ++++."""
    payload = json.loads(line)
    raw = payload["instance"] if isinstance(payload, dict) else str(payload)
    parts = raw.split("++++")
    if len(parts) < 12:
        raise ValueError(f"bad instance fields ({len(parts)}): {raw[:80]}")
    split, para_id, step, sentence, entity, tok_joined = parts[:6]
    before, after, action, tags, loc_from, loc_to = parts[6:12]
    tokens = [t.lower() for t in tok_joined.split("####") if t != ""]
    entity_tokens = tokenize_words(entity)
    return {
        "split": split.strip().lower(),
        "para_id": str(para_id),
        "step": int(step),
        "sentence": sentence,
        "entity": entity.strip().lower(),
        "entity_tokens": entity_tokens,
        "tokens": tokens,
        "before": before,
        "after": after,
        "action": action.strip().upper(),
        "action_id": int(ACTION_TO_ID.get(action.strip().upper(), ACTION_NONE)),
        "tags": tags,
        "loc_from": loc_from.strip().lower(),
        "loc_to": loc_to.strip().lower(),
        "state": loc_to_state(loc_from),
        "next_state": loc_to_state(loc_to),
    }


def load_jsonl_split(path: Path, split_name: SplitName) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = parse_instance_line(line)
            row["split"] = split_name
            rows.append(row)
    return rows


def verify_raw_shas(raw_dir: Path, *, strict: bool = True) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, expected in EXPECTED_SHA.items():
        path = raw_dir / name
        if not path.is_file():
            msg = f"missing raw file: {path}"
            if strict:
                raise FileNotFoundError(msg)
            out[name] = "missing"
            continue
        digest = file_sha256(path)
        out[name] = digest
        if strict and digest != expected:
            raise RuntimeError(f"SHA mismatch {name}: got {digest}, want {expected}")
    return out


def build_vocab(train_rows: list[dict[str, Any]], cap: int = VOCAB_CAP) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in train_rows:
        counts.update(row["tokens"])
        counts.update(row["entity_tokens"])
    # Reserve 4 specials; keep up to (cap - 4) most frequent train tokens.
    keep = max(0, int(cap) - len(SPECIALS))
    vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIALS)}
    for tok, _ in counts.most_common(keep):
        if tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


def encode_pair(
    entity_tokens: list[str],
    sentence_tokens: list[str],
    vocab: dict[str, int],
    max_len: int = MAX_LEN,
) -> np.ndarray:
    """Fair input: [ENT] entity_tokens [SEP] sentence_tokens → ids, pad/truncate to max_len."""
    ids = [ENT]
    for tok in entity_tokens:
        ids.append(vocab.get(tok, UNK))
    ids.append(SEP)
    for tok in sentence_tokens:
        ids.append(vocab.get(tok, UNK))
    if len(ids) > max_len:
        ids = ids[:max_len]
    if len(ids) < max_len:
        ids = ids + [PAD] * (max_len - len(ids))
    return np.asarray(ids, dtype=np.int64)


def annotate_entity_cardinality(rows: list[dict[str, Any]]) -> None:
    """Mark single- vs multi-entity sentences by (para_id, step, sentence)."""
    groups: dict[tuple[str, int, str], set[str]] = defaultdict(set)
    for row in rows:
        groups[(row["para_id"], int(row["step"]), row["sentence"])].add(row["entity"])
    for row in rows:
        key = (row["para_id"], int(row["step"]), row["sentence"])
        n_ent = len(groups[key])
        row["n_entities_in_sentence"] = int(n_ent)
        row["entity_cardinality"] = "single" if n_ent <= 1 else "multi"


def held_seen_entities(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> tuple[set[str], set[str]]:
    train_ents = {r["entity"] for r in train_rows}
    test_ents = {r["entity"] for r in test_rows}
    held = {e for e in test_ents if e not in train_ents}
    seen = {e for e in test_ents if e in train_ents}
    return held, seen


def make_non_entity_negatives(
    rows: list[dict[str, Any]],
    vocab: dict[str, int],
    rng: np.random.Generator,
    per_row: int = 1,
) -> list[dict[str, Any]]:
    """Synthetic NON_ENTITY negatives: random train-vocab span paired with a real sentence."""
    vocab_toks = [t for t, i in vocab.items() if i >= len(SPECIALS)]
    if not vocab_toks:
        return []
    out: list[dict[str, Any]] = []
    for row in rows:
        for _ in range(int(per_row)):
            n = int(rng.integers(1, 3))
            fake = [str(vocab_toks[int(rng.integers(0, len(vocab_toks)))]) for _ in range(n)]
            fake_ent = " ".join(fake)
            clone = dict(row)
            clone["entity"] = fake_ent
            clone["entity_tokens"] = fake
            clone["state"] = STATE_NON_ENTITY
            clone["next_state"] = STATE_NON_ENTITY
            clone["action"] = "NONE"
            clone["action_id"] = ACTION_NONE
            clone["is_negative"] = True
            clone["is_mod_frag"] = False
            clone["token_ids"] = encode_pair(fake, row["tokens"], vocab)
            out.append(clone)
    return out


def make_mod_frag_spikes(
    rows: list[dict[str, Any]],
    vocab: dict[str, int],
    rng: np.random.Generator,
    per_para: int = 2,
) -> list[dict[str, Any]]:
    """MOD_FRAG spikes: adjective/adverb/function-word fragments from real sentences."""
    by_para: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_para[row["para_id"]].append(row)
    frag_pool = [t for t in _MOD_FRAGGERS if t in vocab]
    if not frag_pool:
        frag_pool = [t for t, i in vocab.items() if i >= len(SPECIALS)][:32]
    out: list[dict[str, Any]] = []
    for para_id, group in by_para.items():
        for k in range(int(per_para)):
            base = group[int(rng.integers(0, len(group)))]
            n = int(rng.integers(1, 3))
            frag = [str(frag_pool[int(rng.integers(0, len(frag_pool)))]) for _ in range(n)]
            clone = dict(base)
            clone["entity"] = " ".join(frag)
            clone["entity_tokens"] = frag
            clone["state"] = STATE_MOD_FRAG
            clone["next_state"] = STATE_MOD_FRAG
            clone["action"] = "NONE"
            clone["action_id"] = ACTION_NONE
            clone["is_negative"] = False
            clone["is_mod_frag"] = True
            clone["token_ids"] = encode_pair(frag, base["tokens"], vocab)
            clone["para_id"] = para_id
            out.append(clone)
    return out


@dataclass
class ProParaBundle:
    """Official splits + fair tokenization + slice metadata."""

    vocab: dict[str, int]
    train: list[dict[str, Any]]
    dev: list[dict[str, Any]]
    test: list[dict[str, Any]]
    held_entities: set[str]
    seen_entities: set[str]
    train_entities: set[str]
    top_k_entities: list[str]
    raw_shas: dict[str, str]
    dataset_sha: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def vocab_size(self) -> int:
        return int(len(self.vocab))


def _encode_rows(rows: list[dict[str, Any]], vocab: dict[str, int]) -> None:
    for row in rows:
        row["token_ids"] = encode_pair(row["entity_tokens"], row["tokens"], vocab)
        row["is_negative"] = False
        row["is_mod_frag"] = False


def _attach_slices(
    rows: list[dict[str, Any]],
    held: set[str],
    seen: set[str],
) -> None:
    for row in rows:
        ent = row["entity"]
        if ent in held:
            row["entity_split"] = "held"
        elif ent in seen or row.get("split") == "train":
            row["entity_split"] = "seen"
        else:
            row["entity_split"] = "other"
        row["active_transition"] = bool(row["action_id"] in (ACTION_CREATE, ACTION_MOVE, ACTION_DESTROY))


def _paragraph_index(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by[row["para_id"]].append(row)
    for para_id in by:
        by[para_id].sort(key=lambda r: (int(r["step"]), r["entity"]))
    return dict(by)


def build_causal_prefix(
    para_rows: list[dict[str, Any]],
    entity: str,
    step: int,
    vocab: dict[str, int],
    max_pos: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack entity-conditioned step inputs for steps ≤ t; return flat ids + step-end indices."""
    entity_rows = [r for r in para_rows if r["entity"] == entity and int(r["step"]) <= int(step)]
    if not entity_rows:
        entity_rows = [r for r in para_rows if int(r["step"]) <= int(step)][:1]
    pieces: list[np.ndarray] = []
    ends: list[int] = []
    cursor = 0
    for row in sorted(entity_rows, key=lambda r: int(r["step"])):
        ids = encode_pair(row["entity_tokens"], row["tokens"], vocab)
        # Drop trailing PAD for packing, keep at least ENT SEP.
        useful = int(np.where(ids != PAD)[0].max()) + 1 if np.any(ids != PAD) else 2
        chunk = ids[:useful]
        pieces.append(chunk)
        cursor += int(chunk.shape[0])
        ends.append(cursor - 1)
    if not pieces:
        flat = np.full(max_pos, PAD, dtype=np.int64)
        return flat, np.zeros((MAX_STEPS,), dtype=np.int64)
    flat = np.concatenate(pieces)
    if flat.shape[0] < max_pos:
        flat = np.concatenate([flat, np.full(max_pos - flat.shape[0], PAD, dtype=np.int64)])
    else:
        flat = flat[:max_pos]
        ends = [min(e, max_pos - 1) for e in ends]
    end_arr = np.zeros((MAX_STEPS,), dtype=np.int64)
    for i, e in enumerate(ends[:MAX_STEPS]):
        end_arr[i] = int(e)
    if len(ends) < MAX_STEPS:
        last = int(ends[-1]) if ends else 0
        for i in range(len(ends), MAX_STEPS):
            end_arr[i] = last
    return flat, end_arr


def aggregate_dataset_sha(raw_shas: dict[str, str], vocab: dict[str, int], counts: dict[str, int]) -> str:
    blob = json.dumps(
        {"raw": raw_shas, "vocab_size": len(vocab), "counts": counts, "specials": list(SPECIALS)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(blob).hexdigest()


def load_propara(
    raw_dir: str | Path | None = None,
    *,
    vocab_cap: int = VOCAB_CAP,
    top_k_cabinets: int = 128,
    seed: int = 0,
    add_negatives: bool = True,
    strict_sha: bool = True,
) -> ProParaBundle:
    """Load official ProPara run1 splits, build train-only vocab, held/seen, negatives/spikes.

    OOV policy (logged in meta):
      - Token OOV → UNK id (1).
      - Entity-string OOV for synthetic two-view: frozen random unit-norm embedding
        rows sampled once per string from seed+hash(entity); never written into the
        train vocab table; injected at the entity-token span during syn OOV only.
    """
    raw = resolve_raw_dir(raw_dir)
    shas = verify_raw_shas(raw, strict=strict_sha)
    train = load_jsonl_split(raw / "propara.run1.train.json", "train")
    dev = load_jsonl_split(raw / "propara.run1.dev.json", "dev")
    test = load_jsonl_split(raw / "propara.run1.test.json", "test")

    vocab = build_vocab(train, cap=vocab_cap)
    _encode_rows(train, vocab)
    _encode_rows(dev, vocab)
    _encode_rows(test, vocab)

    annotate_entity_cardinality(train)
    annotate_entity_cardinality(dev)
    annotate_entity_cardinality(test)

    held, seen = held_seen_entities(train, test)
    train_ents = sorted({r["entity"] for r in train})
    # Frequency-rank train entities for frozen QR cabinets (+ μ∅ added in model).
    ent_freq = Counter(r["entity"] for r in train)
    top_k = [e for e, _ in ent_freq.most_common(int(top_k_cabinets))]

    _attach_slices(train, held, seen)
    _attach_slices(dev, held, seen)
    _attach_slices(test, held, seen)

    rng = np.random.default_rng(int(seed) + 17)
    extras: list[dict[str, Any]] = []
    if add_negatives:
        extras.extend(make_non_entity_negatives(train, vocab, rng, per_row=1))
        extras.extend(make_mod_frag_spikes(train, vocab, rng, per_para=2))
        for row in extras:
            row["entity_cardinality"] = row.get("entity_cardinality", "single")
            row["n_entities_in_sentence"] = int(row.get("n_entities_in_sentence", 1))
            row["entity_split"] = "seen"
            row["active_transition"] = False
        train = list(train) + extras

    counts = {
        "train_rows": int(sum(1 for r in train if not r.get("is_negative") and not r.get("is_mod_frag"))),
        "train_with_synth": int(len(train)),
        "dev_rows": int(len(dev)),
        "test_rows": int(len(test)),
        "train_paras": int(len({r["para_id"] for r in train})),
        "held_entities": int(len(held)),
        "seen_entities": int(len(seen)),
        "vocab_size": int(len(vocab)),
        "negatives": int(sum(1 for r in train if r.get("is_negative"))),
        "mod_frags": int(sum(1 for r in train if r.get("is_mod_frag"))),
    }
    dataset_sha = aggregate_dataset_sha(shas, vocab, counts)
    meta = {
        "oov_token_policy": "map unknown tokens to UNK id=1",
        "oov_entity_syn_policy": (
            "frozen random unit-norm rows for OOV entity strings used in syn two-view; "
            "seeded by sha1(entity)|seed; not added to vocab; injected over entity span; "
            "coupled (detach_context=False)"
        ),
        "input_format": "[ENT] entity_tokens [SEP] sentence_tokens",
        "max_len": MAX_LEN,
        "vocab_cap": int(vocab_cap),
        "special_ids": {"PAD": PAD, "UNK": UNK, "ENT": ENT, "SEP": SEP},
        "state_labels": {
            "ABSENT": STATE_ABSENT,
            "UNKNOWN": STATE_UNKNOWN,
            "PRESENT": STATE_PRESENT,
            "NON_ENTITY": STATE_NON_ENTITY,
            "MOD_FRAG": STATE_MOD_FRAG,
        },
        "actions": ACTION_TO_ID,
        "counts": counts,
        "paragraph_index_train": len(_paragraph_index(train)),
        "raw_dir": str(raw),
    }
    return ProParaBundle(
        vocab=vocab,
        train=train,
        dev=dev,
        test=test,
        held_entities=held,
        seen_entities=seen,
        train_entities=set(train_ents),
        top_k_entities=top_k,
        raw_shas=shas,
        dataset_sha=dataset_sha,
        meta=meta,
    )


def pad_batch(rows: list[np.ndarray], max_len: int = MAX_LEN) -> np.ndarray:
    out = np.full((len(rows), max_len), PAD, dtype=np.int64)
    for i, row in enumerate(rows):
        arr = np.asarray(row, dtype=np.int64).reshape(-1)
        n = min(int(arr.shape[0]), max_len)
        out[i, :n] = arr[:n]
    return out


def iter_batches(
    rows: list[dict[str, Any]],
    batch_size: int,
    rng: np.random.Generator | None = None,
) -> list[list[dict[str, Any]]]:
    order = np.arange(len(rows))
    if rng is not None:
        rng.shuffle(order)
    batches: list[list[dict[str, Any]]] = []
    for start in range(0, len(rows), int(batch_size)):
        idx = order[start : start + int(batch_size)]
        batches.append([rows[int(i)] for i in idx])
    return batches
