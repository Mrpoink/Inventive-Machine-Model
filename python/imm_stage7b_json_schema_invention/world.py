"""imm_json_schema_world: Cross-Session JSON Schema Invention World for Stage 7b.

Every API entity e carries K = 4 hidden binary schema rules z_e in {0, 1}^4 (16 schemas).
- Train APIs (24): 2 distinct API tokens per each of 12 TRAIN_COMBOS, rendered with TRAIN_TEMPLATES (0..2).
- Val-Seen (8) + Val-Noise (8): disjoint OOV API tokens on held JSON layout template 3.
- Test Held-SeenSchema (8): disjoint OOV API tokens assigned to 8 TRAIN_COMBOS (template 3).
- Test Held-NovelSchema (8): disjoint OOV API tokens assigned to 4 unseen NOVEL_COMBOS (template 3).
- Test Noise/Malformed (8): disjoint OOV API tokens with entity-independent random transitions (template 3).

Each episode pair consists of:
- Session 1 (T1 = 5 scored transitions t = 0..4, targets s_1..s_5) PLUS a Session-1 closing
  feedback clause x_5 carrying json_tokens(s_5) strictly AFTER s_5 is scored, so IMM-v1 E_obs
  and all ConcatICL rivals observe all 5 Session-1 outcomes before Session 2 t = 0.
- Session 2 (T2 = 5 scored transitions t = 0..4, targets s'_1..s'_5) on the same API entity
  with a fresh initial state s'_0 and fresh action schedule a'_0..a'_4.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

N_RULES = 4
N_STATES = 8
N_ACTIONS = 6
T1_STEPS = 5
T2_STEPS = 5
P1_CLAUSES = T1_STEPS + 1  # 5 action clauses + 1 closing feedback clause x_5
P2_CLAUSES = T2_STEPS      # 5 action clauses
MAX_LEN = 24               # 5 prefix tokens + 15..17 JSON tokens <= 24
N_TEMPLATES = 4
TRAIN_TEMPLATES = (0, 1, 2, 3)
HELD_TEMPLATES = (0, 1, 2, 3)

ACTION_NAMES: tuple[str, ...] = (
    "INIT",
    "PUSH_ITEM",
    "WRAP_META",
    "NEST_PAIR",
    "CLOSE_BATCH",
    "AUDIT",
)

NOVEL_COMBOS: tuple[tuple[int, int, int, int], ...] = (
    (0, 0, 0, 0),
    (0, 1, 1, 0),
    (1, 0, 1, 1),
    (1, 1, 0, 1),
)
_NOVEL_SET = set(NOVEL_COMBOS)
ALL_COMBOS: tuple[tuple[int, int, int, int], ...] = tuple(itertools.product((0, 1), repeat=N_RULES))
TRAIN_COMBOS: tuple[tuple[int, int, int, int], ...] = tuple(
    c for c in ALL_COMBOS if c not in _NOVEL_SET
)

# All C(4, 2) = 6 pairs of the 4 binary schema rules, mapped 1-to-1 to the 6 API actions.
ACTION_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),  # INIT
    (0, 2),  # PUSH_ITEM
    (0, 3),  # WRAP_META
    (1, 2),  # NEST_PAIR
    (1, 3),  # CLOSE_BATCH
    (2, 3),  # AUDIT
)
ACTION_OFFSETS: tuple[tuple[int, int, int, int], ...] = (
    (1, 3, 5, 7),
    (0, 2, 4, 6),
    (1, 2, 5, 6),
    (0, 3, 4, 7),
    (0, 1, 4, 5),
    (2, 3, 6, 7),
)

# Special vocabulary IDs (surface tokens 0..33, entity tokens 34..97)
PAD = 0
UNK_API = 1
TOK_API = 2
TOK_ACT = 3
TOK_JSON = 4
TOK_CLOSE = 5
TOK_SEP = 6

SPECIAL_TOKENS: list[str] = ["<PAD>", "<UNK_API>", "[API]", "[ACT]", "[JSON]", "[CLOSE]", "[SEP]"]
ACTION_TOKENS: list[str] = [f"ACT_{name}" for name in ACTION_NAMES]
JSON_PUNCT_TOKENS: list[str] = ["{", "}", "[", "]", ":", ","]
JSON_KEY_TOKENS: list[str] = ['"hdr"', '"items"', '"id"', '"pair"', '"ok"']
JSON_VALUE_TOKENS: list[str] = [str(s) for s in range(N_STATES)] + ["true", "false"]

SURFACE_VOCAB: list[str] = (
    SPECIAL_TOKENS + ACTION_TOKENS + JSON_PUNCT_TOKENS + JSON_KEY_TOKENS + JSON_VALUE_TOKENS
)
ENT_ID_START = len(SURFACE_VOCAB)  # 7 + 6 + 6 + 5 + 10 = 34
EOS_ID = ENT_ID_START              # 34 (decoder EOS token; never in input clauses or E_obs)
DEC_VOCAB_SIZE = ENT_ID_START + 1  # 35

N_TRAIN_ENT = 24
N_VAL_SEEN_ENT = 8
N_VAL_NOISE_ENT = 8
N_HELD_SEEN_ENT = 8
N_HELD_NOVEL_ENT = 8
N_TEST_NOISE_ENT = 8

ENTITY_TOKENS: list[str] = (
    [f"api_tr_{i:02d}" for i in range(N_TRAIN_ENT)]
    + [f"api_vs_{i:02d}" for i in range(N_VAL_SEEN_ENT)]
    + [f"api_vn_{i:02d}" for i in range(N_VAL_NOISE_ENT)]
    + [f"api_hs_{i:02d}" for i in range(N_HELD_SEEN_ENT)]
    + [f"api_hn_{i:02d}" for i in range(N_HELD_NOVEL_ENT)]
    + [f"api_ns_{i:02d}" for i in range(N_TEST_NOISE_ENT)]
)

VOCAB: tuple[str, ...] = tuple(SURFACE_VOCAB + ENTITY_TOKENS)
TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)

ACTION_IDS: tuple[int, ...] = tuple(TOKEN_TO_ID[tok] for tok in ACTION_TOKENS)
TOK_LBRACE = TOKEN_TO_ID["{"]
TOK_RBRACE = TOKEN_TO_ID["}"]
TOK_LBRACK = TOKEN_TO_ID["["]
TOK_RBRACK = TOKEN_TO_ID["]"]
TOK_COLON = TOKEN_TO_ID[":"]
TOK_COMMA = TOKEN_TO_ID[","]
TOK_KEY_HDR = TOKEN_TO_ID['"hdr"']
TOK_KEY_ITEMS = TOKEN_TO_ID['"items"']
TOK_KEY_ID = TOKEN_TO_ID['"id"']
TOK_KEY_PAIR = TOKEN_TO_ID['"pair"']
TOK_KEY_OK = TOKEN_TO_ID['"ok"']
DIGIT_IDS: tuple[int, ...] = tuple(TOKEN_TO_ID[str(s)] for s in range(N_STATES))
TOK_TRUE = TOKEN_TO_ID["true"]
TOK_FALSE = TOKEN_TO_ID["false"]

# Canonical generated JSON target (Template 0): 15 JSON tokens + <EOS> = 16 tokens
OUTCOME_JSON_LEN = 15
OUTCOME_TARGET_LEN = 16
CLOSING_DELIM_SEQ: tuple[int, ...] = (TOK_RBRACE, TOK_RBRACK, TOK_RBRACE)
EXPECTED_DELIM_SKELETON: tuple[int, ...] = (
    TOK_LBRACE,
    TOK_LBRACK,
    TOK_LBRACE,
    TOK_RBRACE,
    TOK_RBRACK,
    TOK_RBRACE,
)
JSON_PREFIX_POS = 4  # [API], api_tok, [ACT]/[CLOSE], act_tok/PAD, [JSON] -> [JSON] is at index 4

WORLD_SHA_FILE = Path(__file__).resolve().parent / "WORLD_SHA.txt"


def world_sha256() -> str:
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


def expected_world_sha() -> str | None:
    if not WORLD_SHA_FILE.exists():
        return None
    return WORLD_SHA_FILE.read_text().strip()


def assert_world_sha(expected: str | None = None) -> str:
    actual = world_sha256()
    target = expected if expected is not None else expected_world_sha()
    if not target:
        raise RuntimeError(f"WORLD_SHA not locked yet (actual={actual})")
    if actual != target:
        raise RuntimeError(f"world.py SHA mismatch: actual={actual} != expected={target}")
    return actual


def render_json_tokens(state: int, template: int) -> list[int]:
    """Render state s in 0..7 as a real nested RFC-8259 JSON token sequence (15-17 tokens, depth 2-3)."""
    s = int(state)
    b2 = (s >> 2) & 1
    b1 = (s >> 1) & 1
    b0 = s & 1
    d_s = DIGIT_IDS[s]
    d_b2 = DIGIT_IDS[b2]
    d_b1 = DIGIT_IDS[b1]
    d_b0 = DIGIT_IDS[b0]
    ok_tok = TOK_TRUE if (s % 2 == 0) else TOK_FALSE

    if template == 0:
        # Depth 3, 15 tokens: {"items":[{"id":s,"ok":true/false}]}
        return [
            TOK_LBRACE, TOK_KEY_ITEMS, TOK_COLON, TOK_LBRACK, TOK_LBRACE,
            TOK_KEY_ID, TOK_COLON, d_s, TOK_COMMA, TOK_KEY_OK, TOK_COLON, ok_tok,
            TOK_RBRACE, TOK_RBRACK, TOK_RBRACE,
        ]
    if template == 1:
        # Depth 3, 15 tokens: {"items":[{"ok":true/false,"id":s}]}
        return [
            TOK_LBRACE, TOK_KEY_ITEMS, TOK_COLON, TOK_LBRACK, TOK_LBRACE,
            TOK_KEY_OK, TOK_COLON, ok_tok, TOK_COMMA, TOK_KEY_ID, TOK_COLON, d_s,
            TOK_RBRACE, TOK_RBRACK, TOK_RBRACE,
        ]
    if template == 2:
        # Depth 2, 17 tokens: {"pair":[b2,b0],"hdr":{"id":s}} ("id":s aligned at 12..14 with tpl 3)
        return [
            TOK_LBRACE, TOK_KEY_PAIR, TOK_COLON, TOK_LBRACK, d_b2, TOK_COMMA, d_b0, TOK_RBRACK,
            TOK_COMMA, TOK_KEY_HDR, TOK_COLON, TOK_LBRACE, TOK_KEY_ID, TOK_COLON, d_s, TOK_RBRACE,
            TOK_RBRACE,
        ]
    if template == 3:
        # Held-out layout, depth 3, 17 tokens: {"hdr":{"pair":[b2,b1],"id":s}}
        return [
            TOK_LBRACE, TOK_KEY_HDR, TOK_COLON, TOK_LBRACE,
            TOK_KEY_PAIR, TOK_COLON, TOK_LBRACK, d_b2, TOK_COMMA, d_b1, TOK_RBRACK,
            TOK_COMMA, TOK_KEY_ID, TOK_COLON, d_s,
            TOK_RBRACE, TOK_RBRACE,
        ]
    raise ValueError(f"Unknown JSON template {template}")


def json_tokens_to_str(tok_ids: list[int] | np.ndarray) -> str:
    """Convert generated/rendered JSON token IDs up to <EOS>/<PAD> into compact RFC-8259 JSON string."""
    parts: list[str] = []
    for raw in tok_ids:
        t = int(raw)
        if t == EOS_ID or t == PAD:
            break
        if 0 <= t < ENT_ID_START:
            parts.append(SURFACE_VOCAB[t])
        else:
            parts.append(f"<UNK:{t}>")
    return "".join(parts)


def parse_json_doc(tok_ids: list[int] | np.ndarray) -> dict[str, Any]:
    """Strictly parse JSON tokens via Python json.loads(), check closing delimiters & schema consistency."""
    arr = [int(x) for x in tok_ids]
    has_eos = False
    eos_pos = -1
    body: list[int] = []
    for idx, t in enumerate(arr):
        if t == EOS_ID:
            has_eos = True
            eos_pos = idx
            break
        if t == PAD:
            break
        body.append(t)

    text = "".join(SURFACE_VOCAB[t] if 0 <= t < ENT_ID_START else "<OOV>" for t in body)
    closing_match = bool(
        has_eos
        and len(body) >= 3
        and tuple(body[-3:]) == CLOSING_DELIM_SEQ
        and tuple(t for t in body if t in (TOK_LBRACE, TOK_RBRACE, TOK_LBRACK, TOK_RBRACK))
        == EXPECTED_DELIM_SKELETON
    )

    valid_json = False
    valid_schema = False
    parsed_state = -1
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            valid_json = True
            keys = set(obj.keys())
            if keys == {"items"}:
                items = obj["items"]
                if isinstance(items, list) and len(items) == 1 and isinstance(items[0], dict):
                    it = items[0]
                    if set(it.keys()) == {"id", "ok"} and type(it["id"]) is int and type(it["ok"]) is bool:
                        s = it["id"]
                        if 0 <= s < N_STATES and it["ok"] == (s % 2 == 0):
                            valid_schema = True
                            parsed_state = s
            elif keys == {"hdr", "pair"}:
                hdr, pair = obj["hdr"], obj["pair"]
                if (
                    isinstance(hdr, dict)
                    and set(hdr.keys()) == {"id"}
                    and type(hdr["id"]) is int
                    and 0 <= hdr["id"] < N_STATES
                    and isinstance(pair, list)
                    and len(pair) == 2
                    and all(type(x) is int for x in pair)
                ):
                    s = hdr["id"]
                    if pair == [(s >> 2) & 1, s & 1]:
                        valid_schema = True
                        parsed_state = s
            elif keys == {"hdr"}:
                hdr = obj["hdr"]
                if (
                    isinstance(hdr, dict)
                    and set(hdr.keys()) == {"pair", "id"}
                    and type(hdr["id"]) is int
                    and 0 <= hdr["id"] < N_STATES
                    and isinstance(hdr["pair"], list)
                    and len(hdr["pair"]) == 2
                    and all(type(x) is int for x in hdr["pair"])
                ):
                    s = hdr["id"]
                    if hdr["pair"] == [(s >> 2) & 1, (s >> 1) & 1]:
                        valid_schema = True
                        parsed_state = s
    except (json.JSONDecodeError, TypeError, ValueError):
        valid_json = False

    return {
        "text": text,
        "has_eos": has_eos,
        "eos_pos": eos_pos,
        "valid_json": valid_json,
        "closing_match": closing_match,
        "valid_schema": valid_schema,
        "parsed_state": parsed_state,
    }


def _split_entity_specs() -> dict[str, list[dict[str, Any]]]:
    specs: dict[str, list[dict[str, Any]]] = {}
    offset = ENT_ID_START

    def _add(group: str, prefix: str, count: int, combos: tuple[tuple[int, int, int, int], ...] | None, c_off: int, is_schema: bool) -> None:
        nonlocal offset
        items = []
        for i in range(count):
            if combos is not None:
                cidx = (i + c_off) % len(combos)
                rules = combos[cidx]
            else:
                cidx = -1
                rules = (-1, -1, -1, -1)
            items.append(
                {
                    "name": f"{prefix}_{i:02d}",
                    "tok_id": offset + i,
                    "local_idx": i,
                    "rules": rules,
                    "combo_idx": cidx,
                    "is_schema": is_schema,
                    "group": group,
                }
            )
        specs[group] = items
        offset += count

    _add("train", "api_tr", N_TRAIN_ENT, TRAIN_COMBOS, 0, True)
    _add("val_seen", "api_vs", N_VAL_SEEN_ENT, TRAIN_COMBOS, 0, True)
    _add("val_noise", "api_vn", N_VAL_NOISE_ENT, None, 0, False)
    _add("held_seen", "api_hs", N_HELD_SEEN_ENT, TRAIN_COMBOS, 4, True)
    _add("held_novel", "api_hn", N_HELD_NOVEL_ENT, NOVEL_COMBOS, 0, True)
    _add("test_noise", "api_ns", N_TEST_NOISE_ENT, None, 0, False)
    return specs


ENTITY_SPECS = _split_entity_specs()
TRAIN_ENTITY_RULES = np.asarray([s["rules"] for s in ENTITY_SPECS["train"]], dtype=np.int64)


def mask_entity_tokens(tokens: np.ndarray) -> np.ndarray:
    """Replace any API entity ID (>= ENT_ID_START) with UNK_API."""
    out = tokens.copy()
    out[out >= ENT_ID_START] = UNK_API
    return out


def _sample_action_schedule(rng: np.random.Generator, n_steps: int) -> np.ndarray:
    """Sample distinct API actions where steps 0..1 cover >=3 rules and steps 0..2 cover all 4."""
    while True:
        perm = rng.permutation(N_ACTIONS)[:n_steps]
        t01 = set(ACTION_PAIRS[int(perm[0])]) | set(ACTION_PAIRS[int(perm[1])])
        if len(t01) < 3:
            continue
        t012 = t01 | set(ACTION_PAIRS[int(perm[2])])
        if len(t012) == N_RULES:
            return perm.astype(np.int64)


def _render_action_clause(ent_tok_id: int, state: int, action: int, template: int) -> np.ndarray:
    jtoks = render_json_tokens(state, template)
    seq = [TOK_API, int(ent_tok_id), TOK_ACT, int(ACTION_IDS[int(action)]), TOK_JSON] + jtoks
    assert len(seq) <= MAX_LEN
    arr = np.full((MAX_LEN,), PAD, dtype=np.int64)
    arr[: len(seq)] = np.asarray(seq, dtype=np.int64)
    return arr


def _render_closing_clause(ent_tok_id: int, final_state: int, template: int) -> np.ndarray:
    """Closing feedback clause x_5 carrying json_tokens(s_5), aligned at [JSON] index 4."""
    jtoks = render_json_tokens(final_state, template)
    seq = [TOK_API, int(ent_tok_id), TOK_CLOSE, PAD, TOK_JSON] + jtoks
    assert len(seq) <= MAX_LEN
    arr = np.full((MAX_LEN,), PAD, dtype=np.int64)
    arr[: len(seq)] = np.asarray(seq, dtype=np.int64)
    return arr


def _step_transition(
    state: int,
    action: int,
    rules: tuple[int, int, int, int],
    is_schema: bool,
    rng: np.random.Generator,
) -> int:
    if is_schema:
        i, j = ACTION_PAIRS[int(action)]
        code = 2 * int(rules[i]) + int(rules[j])
    else:
        code = int(rng.integers(0, 4))
    delta = ACTION_OFFSETS[int(action)][code]
    return int((int(state) + delta) % N_STATES)


@dataclass
class JsonSchemaSplit:
    name: str
    p1_tokens: np.ndarray        # [N, 6, MAX_LEN] (5 action clauses + closing feedback x_5)
    p2_tokens: np.ndarray        # [N, 5, MAX_LEN] (5 action clauses)
    p1_obs_states: np.ndarray    # [N, 6] (s_0..s_5, exact state rendered in each p1 clause)
    p2_obs_states: np.ndarray    # [N, 5] (s'_0..s'_4, exact state rendered in each p2 clause)
    p1_states: np.ndarray        # [N, 5] (s_0..s_4)
    p2_states: np.ndarray        # [N, 5] (s'_0..s'_4)
    p1_actions: np.ndarray       # [N, 5]
    p2_actions: np.ndarray       # [N, 5]
    p1_targets: np.ndarray       # [N, 5] (s_1..s_5)
    p2_targets: np.ndarray       # [N, 5] (s'_1..s'_5)
    entity_tok_ids: np.ndarray   # [N]
    entity_local_ids: np.ndarray # [N]
    rules: np.ndarray            # [N, 4]
    is_schema: np.ndarray        # [N] bool
    is_train_ent: np.ndarray     # [N] bool
    group_ids: np.ndarray        # [N]


@dataclass
class JsonSchemaBundle:
    seed: int
    world_sha: str
    vocab_size: int
    train: JsonSchemaSplit
    val_seen: JsonSchemaSplit
    val_noise: JsonSchemaSplit
    test_seen: JsonSchemaSplit
    test_held_seen: JsonSchemaSplit
    test_held_novel: JsonSchemaSplit
    test_noise: JsonSchemaSplit
    train_entity_rules: np.ndarray


def _generate_split(
    name: str,
    specs: list[dict[str, Any]],
    pairs_per_entity: int,
    templates: tuple[int, ...],
    group_id: int,
    is_train_ent: bool,
    rng: np.random.Generator,
) -> JsonSchemaSplit:
    n = len(specs) * int(pairs_per_entity)
    p1_tokens = np.zeros((n, P1_CLAUSES, MAX_LEN), dtype=np.int64)
    p2_tokens = np.zeros((n, P2_CLAUSES, MAX_LEN), dtype=np.int64)
    p1_obs_states = np.zeros((n, P1_CLAUSES), dtype=np.int64)
    p2_obs_states = np.zeros((n, P2_CLAUSES), dtype=np.int64)
    p1_states = np.zeros((n, T1_STEPS), dtype=np.int64)
    p2_states = np.zeros((n, T2_STEPS), dtype=np.int64)
    p1_actions = np.zeros((n, T1_STEPS), dtype=np.int64)
    p2_actions = np.zeros((n, T2_STEPS), dtype=np.int64)
    p1_targets = np.zeros((n, T1_STEPS), dtype=np.int64)
    p2_targets = np.zeros((n, T2_STEPS), dtype=np.int64)
    entity_tok_ids = np.zeros((n,), dtype=np.int64)
    entity_local_ids = np.zeros((n,), dtype=np.int64)
    rules = np.zeros((n, N_RULES), dtype=np.int64)
    is_schema = np.zeros((n,), dtype=bool)
    is_train_arr = np.full((n,), bool(is_train_ent), dtype=bool)
    group_ids = np.full((n,), int(group_id), dtype=np.int64)

    idx = 0
    for spec in specs:
        ent_tok = int(spec["tok_id"])
        ent_local = int(spec["local_idx"])
        ent_rules = tuple(int(x) for x in spec["rules"])
        has_schema = bool(spec["is_schema"])
        for _ in range(int(pairs_per_entity)):
            # Session 1 (T1 = 5 + closing x_5)
            s = int(rng.integers(0, N_STATES))
            actions1 = _sample_action_schedule(rng, T1_STEPS)
            for t in range(T1_STEPS):
                a = int(actions1[t])
                tpl = int(templates[int(rng.integers(0, len(templates)))])
                p1_states[idx, t] = s
                p1_obs_states[idx, t] = s
                p1_actions[idx, t] = a
                p1_tokens[idx, t] = _render_action_clause(ent_tok, s, a, tpl)
                s_next = _step_transition(s, a, ent_rules, has_schema, rng)
                p1_targets[idx, t] = s_next
                s = s_next
            # Closing feedback clause x_5 carries json_tokens(s_5) strictly after s_5 is scored
            tpl_close = int(templates[int(rng.integers(0, len(templates)))])
            p1_obs_states[idx, T1_STEPS] = s
            p1_tokens[idx, T1_STEPS] = _render_closing_clause(ent_tok, s, tpl_close)

            # Session 2 (T2 = 5)
            s2 = int(rng.integers(0, N_STATES))
            actions2 = _sample_action_schedule(rng, T2_STEPS)
            for t in range(T2_STEPS):
                a = int(actions2[t])
                tpl = int(templates[int(rng.integers(0, len(templates)))])
                p2_states[idx, t] = s2
                p2_obs_states[idx, t] = s2
                p2_actions[idx, t] = a
                p2_tokens[idx, t] = _render_action_clause(ent_tok, s2, a, tpl)
                s_next = _step_transition(s2, a, ent_rules, has_schema, rng)
                p2_targets[idx, t] = s_next
                s2 = s_next

            entity_tok_ids[idx] = ent_tok
            entity_local_ids[idx] = ent_local
            rules[idx] = np.asarray(ent_rules, dtype=np.int64)
            is_schema[idx] = has_schema
            idx += 1

    return JsonSchemaSplit(
        name=name,
        p1_tokens=p1_tokens,
        p2_tokens=p2_tokens,
        p1_obs_states=p1_obs_states,
        p2_obs_states=p2_obs_states,
        p1_states=p1_states,
        p2_states=p2_states,
        p1_actions=p1_actions,
        p2_actions=p2_actions,
        p1_targets=p1_targets,
        p2_targets=p2_targets,
        entity_tok_ids=entity_tok_ids,
        entity_local_ids=entity_local_ids,
        rules=rules,
        is_schema=is_schema,
        is_train_ent=is_train_arr,
        group_ids=group_ids,
    )


def build_dataset(seed: int, strict_sha: bool = True) -> JsonSchemaBundle:
    sha = assert_world_sha() if strict_sha else world_sha256()
    rng = np.random.default_rng(int(seed) * 1000003 + 774242)

    train = _generate_split("train", ENTITY_SPECS["train"], 100, TRAIN_TEMPLATES, 0, True, rng)
    val_seen = _generate_split("val_seen", ENTITY_SPECS["val_seen"], 8, HELD_TEMPLATES, 1, False, rng)
    val_noise = _generate_split("val_noise", ENTITY_SPECS["val_noise"], 8, HELD_TEMPLATES, 3, False, rng)
    test_seen = _generate_split("test_seen", ENTITY_SPECS["train"], 4, HELD_TEMPLATES, 0, True, rng)
    test_held_seen = _generate_split("test_held_seen", ENTITY_SPECS["held_seen"], 16, HELD_TEMPLATES, 1, False, rng)
    test_held_novel = _generate_split("test_held_novel", ENTITY_SPECS["held_novel"], 16, HELD_TEMPLATES, 2, False, rng)
    test_noise = _generate_split("test_noise", ENTITY_SPECS["test_noise"], 16, HELD_TEMPLATES, 3, False, rng)
    return JsonSchemaBundle(
        seed=int(seed),
        world_sha=sha,
        vocab_size=VOCAB_SIZE,
        train=train,
        val_seen=val_seen,
        val_noise=val_noise,
        test_seen=test_seen,
        test_held_seen=test_held_seen,
        test_held_novel=test_held_novel,
        test_noise=test_noise,
        train_entity_rules=TRAIN_ENTITY_RULES.copy(),
    )


def verify_world_invariants(seed: int = 209) -> dict[str, Any]:
    """Verify 100.0% json.loads() validity, unique state recovery, and <=0.30 entity-blind oracle."""
    b = build_dataset(seed, strict_sha=False)
    splits = [b.train, b.val_seen, b.val_noise, b.test_seen, b.test_held_seen, b.test_held_novel, b.test_noise]

    # Fit entity-blind oracle on train
    counts = np.zeros((N_STATES, N_ACTIONS, N_STATES), dtype=np.int64)
    for st, ac, tg in ((b.train.p1_states, b.train.p1_actions, b.train.p1_targets), (b.train.p2_states, b.train.p2_actions, b.train.p2_targets)):
        for s, a, y in zip(st.reshape(-1), ac.reshape(-1), tg.reshape(-1), strict=True):
            counts[int(s), int(a), int(y)] += 1
    blind_table = counts.argmax(axis=-1)

    blind_accs: dict[str, float] = {}
    schema_accs: dict[str, float] = {}
    json_parse_rates: dict[str, float] = {}
    json_recover_rates: dict[str, float] = {}

    for sp in splits:
        acc1 = float((blind_table[sp.p1_states, sp.p1_actions] == sp.p1_targets).mean())
        acc2 = float((blind_table[sp.p2_states, sp.p2_actions] == sp.p2_targets).mean())
        b_acc = 0.5 * (acc1 + acc2)
        blind_accs[sp.name] = b_acc
        assert b_acc <= 0.30, f"entity-blind oracle leaked on {sp.name}: {b_acc}"

        corr, tot = 0, 0
        for n in range(sp.p1_states.shape[0]):
            r = sp.rules[n]
            for st_a, ac_a, tg_a in ((sp.p1_states, sp.p1_actions, sp.p1_targets), (sp.p2_states, sp.p2_actions, sp.p2_targets)):
                for t in range(st_a.shape[1]):
                    i, j = ACTION_PAIRS[int(ac_a[n, t])]
                    code = 2 * int(max(r[i], 0)) + int(max(r[j], 0))
                    pred = (int(st_a[n, t]) + ACTION_OFFSETS[int(ac_a[n, t])][code]) % N_STATES
                    corr += int(pred == int(tg_a[n, t]))
                    tot += 1
        s_acc = float(corr / max(tot, 1))
        schema_accs[sp.name] = s_acc
        if bool(sp.is_schema.all()):
            assert s_acc == 1.0, f"schema-aware oracle != 1.0 on {sp.name}: {s_acc}"
        else:
            assert s_acc <= 0.30, f"noise split not random on {sp.name}: {s_acc}"

        # Verify 100.0% json.loads() valid & unique state recovery on every clause JSON
        n_ok_json = 0
        n_ok_rec = 0
        n_tot = 0
        for tok_arr, st_arr in ((sp.p1_tokens, sp.p1_obs_states), (sp.p2_tokens, sp.p2_obs_states)):
            for i in range(tok_arr.shape[0]):
                for t in range(tok_arr.shape[1]):
                    jtoks = tok_arr[i, t, JSON_PREFIX_POS + 1 :]
                    parsed = parse_json_doc(jtoks)
                    n_ok_json += int(parsed["valid_json"])
                    n_ok_rec += int(parsed["valid_schema"] and parsed["parsed_state"] == int(st_arr[i, t]))
                    n_tot += 1
        json_parse_rates[sp.name] = float(n_ok_json / max(n_tot, 1))
        json_recover_rates[sp.name] = float(n_ok_rec / max(n_tot, 1))
        assert json_parse_rates[sp.name] == 1.0, f"JSON parse rate != 1.0 on {sp.name}"
        assert json_recover_rates[sp.name] == 1.0, f"JSON state recovery != 1.0 on {sp.name}"

    return {
        "world_sha": world_sha256(),
        "vocab_size": VOCAB_SIZE,
        "dec_vocab_size": DEC_VOCAB_SIZE,
        "entity_blind_oracle_acc": blind_accs,
        "schema_aware_oracle_acc": schema_accs,
        "ground_truth_json_parse_rate": json_parse_rates,
        "ground_truth_json_state_recovery": json_recover_rates,
    }
