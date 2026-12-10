"""Deterministic anti-BoW Latent-Physics World for Stage 4a RLS Falsification.

Every physics entity e carries K = 4 hidden binary traits z_e in {0, 1}^4 (16 types).
- Train entities (24): 2 distinct entity tokens per each of 12 TRAIN_COMBOS.
- Val-SeenCombo (8) + Val-Noise (8): disjoint OOV tokens on held templates 4..5.
- Test Held-SeenCombo (8): disjoint OOV tokens assigned to 8 TRAIN_COMBOS.
- Test Held-NovelCombo (8): disjoint OOV tokens assigned to 4 held-out NOVEL_COMBOS.
- Test Noise/Absent (8): disjoint OOV tokens whose transitions are entity-independent.

Each paragraph has T = 6 causal steps (clauses x_0..x_5, targets y_t = s_{t+1}),
followed at eval (and linked in train) by Paragraph 2 on the same entity with a
fresh initial state s_0 and fresh action schedule a_0..a_5.
"""

from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

N_TRAITS = 4
N_STATES = 8
N_ACTIONS = 8
T_STEPS = 6
MAX_LEN = 16
N_MODS = 16
N_TEMPLATES = 6
TRAIN_TEMPLATES = (0, 1, 2, 3)
HELD_TEMPLATES = (4, 5)

NOVEL_COMBOS: tuple[tuple[int, int, int, int], ...] = (
    (0, 0, 0, 0),
    (0, 1, 1, 0),
    (1, 0, 1, 1),
    (1, 1, 0, 1),
)
_NOVEL_SET = set(NOVEL_COMBOS)
ALL_COMBOS: tuple[tuple[int, int, int, int], ...] = tuple(itertools.product((0, 1), repeat=N_TRAITS))
TRAIN_COMBOS: tuple[tuple[int, int, int, int], ...] = tuple(
    c for c in ALL_COMBOS if c not in _NOVEL_SET
)

# Each action queries a pair of traits (i, j) -> 4-way deterministic offset mod 8.
ACTION_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
    (0, 1),
    (2, 3),
)
ACTION_OFFSETS: tuple[tuple[int, int, int, int], ...] = (
    (1, 3, 5, 7),
    (0, 2, 4, 6),
    (1, 2, 5, 6),
    (0, 3, 4, 7),
    (0, 1, 4, 5),
    (2, 3, 6, 7),
    (2, 0, 6, 4),
    (3, 1, 7, 5),
)

# Special vocabulary IDs
PAD = 0
UNK_ENT = 1
TOK_ENT = 2
TOK_OBS = 3
TOK_ACT = 4
TOK_SEP = 5

SPECIAL_TOKENS = ["<PAD>", "<UNK_ENT>", "[ENT]", "[OBS]", "[ACT]", "[SEP]"]
STATE_TOKENS = [tok for s in range(N_STATES) for tok in (f"st_{s}_a", f"st_{s}_b")]
ACTION_TOKENS = [tok for a in range(N_ACTIONS) for tok in (f"ac_{a}_a", f"ac_{a}_b")]
MOD_TOKENS = [f"mod_{m:02d}" for m in range(N_MODS)]

SURFACE_VOCAB = SPECIAL_TOKENS + STATE_TOKENS + ACTION_TOKENS + MOD_TOKENS
ENT_ID_START = len(SURFACE_VOCAB)  # 6 + 16 + 16 + 16 = 54

N_TRAIN_ENT = 24
N_VAL_SEEN_ENT = 8
N_VAL_NOISE_ENT = 8
N_HELD_SEEN_ENT = 8
N_HELD_NOVEL_ENT = 8
N_TEST_NOISE_ENT = 8

ENTITY_TOKENS: list[str] = (
    [f"ent_tr_{i:02d}" for i in range(N_TRAIN_ENT)]
    + [f"ent_vs_{i:02d}" for i in range(N_VAL_SEEN_ENT)]
    + [f"ent_vn_{i:02d}" for i in range(N_VAL_NOISE_ENT)]
    + [f"ent_hs_{i:02d}" for i in range(N_HELD_SEEN_ENT)]
    + [f"ent_hn_{i:02d}" for i in range(N_HELD_NOVEL_ENT)]
    + [f"ent_ns_{i:02d}" for i in range(N_TEST_NOISE_ENT)]
)

VOCAB: tuple[str, ...] = tuple(SURFACE_VOCAB + ENTITY_TOKENS)
TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)

STATE_PAIR_IDS: tuple[tuple[int, int], ...] = tuple(
    (TOKEN_TO_ID[f"st_{s}_a"], TOKEN_TO_ID[f"st_{s}_b"]) for s in range(N_STATES)
)
ACTION_PAIR_IDS: tuple[tuple[int, int], ...] = tuple(
    (TOKEN_TO_ID[f"ac_{a}_a"], TOKEN_TO_ID[f"ac_{a}_b"]) for a in range(N_ACTIONS)
)
MOD_IDS: tuple[int, ...] = tuple(TOKEN_TO_ID[f"mod_{m:02d}"] for m in range(N_MODS))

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


def _split_entity_specs() -> dict[str, list[dict[str, Any]]]:
    specs: dict[str, list[dict[str, Any]]] = {}
    offset = ENT_ID_START

    train_specs = []
    for i in range(N_TRAIN_ENT):
        combo = TRAIN_COMBOS[i % len(TRAIN_COMBOS)]
        train_specs.append(
            {
                "name": f"ent_tr_{i:02d}",
                "tok_id": offset + i,
                "local_idx": i,
                "traits": combo,
                "combo_idx": i % len(TRAIN_COMBOS),
                "is_physics": True,
                "group": "train",
            }
        )
    specs["train"] = train_specs
    offset += N_TRAIN_ENT

    val_seen_specs = []
    for i in range(N_VAL_SEEN_ENT):
        cidx = i % len(TRAIN_COMBOS)
        val_seen_specs.append(
            {
                "name": f"ent_vs_{i:02d}",
                "tok_id": offset + i,
                "local_idx": i,
                "traits": TRAIN_COMBOS[cidx],
                "combo_idx": cidx,
                "is_physics": True,
                "group": "val_seen",
            }
        )
    specs["val_seen"] = val_seen_specs
    offset += N_VAL_SEEN_ENT

    val_noise_specs = []
    for i in range(N_VAL_NOISE_ENT):
        val_noise_specs.append(
            {
                "name": f"ent_vn_{i:02d}",
                "tok_id": offset + i,
                "local_idx": i,
                "traits": (-1, -1, -1, -1),
                "combo_idx": -1,
                "is_physics": False,
                "group": "val_noise",
            }
        )
    specs["val_noise"] = val_noise_specs
    offset += N_VAL_NOISE_ENT

    held_seen_specs = []
    for i in range(N_HELD_SEEN_ENT):
        cidx = (i + 4) % len(TRAIN_COMBOS)
        held_seen_specs.append(
            {
                "name": f"ent_hs_{i:02d}",
                "tok_id": offset + i,
                "local_idx": i,
                "traits": TRAIN_COMBOS[cidx],
                "combo_idx": cidx,
                "is_physics": True,
                "group": "held_seen",
            }
        )
    specs["held_seen"] = held_seen_specs
    offset += N_HELD_SEEN_ENT

    held_novel_specs = []
    for i in range(N_HELD_NOVEL_ENT):
        cidx = i % len(NOVEL_COMBOS)
        held_novel_specs.append(
            {
                "name": f"ent_hn_{i:02d}",
                "tok_id": offset + i,
                "local_idx": i,
                "traits": NOVEL_COMBOS[cidx],
                "combo_idx": cidx,
                "is_physics": True,
                "group": "held_novel",
            }
        )
    specs["held_novel"] = held_novel_specs
    offset += N_HELD_NOVEL_ENT

    test_noise_specs = []
    for i in range(N_TEST_NOISE_ENT):
        test_noise_specs.append(
            {
                "name": f"ent_ns_{i:02d}",
                "tok_id": offset + i,
                "local_idx": i,
                "traits": (-1, -1, -1, -1),
                "combo_idx": -1,
                "is_physics": False,
                "group": "test_noise",
            }
        )
    specs["test_noise"] = test_noise_specs
    return specs


ENTITY_SPECS = _split_entity_specs()
TRAIN_ENTITY_TRAITS = np.asarray([s["traits"] for s in ENTITY_SPECS["train"]], dtype=np.int64)


def mask_entity_tokens(tokens: np.ndarray) -> np.ndarray:
    """Replace any entity vocabulary ID (>= ENT_ID_START) with UNK_ENT."""
    out = tokens.copy()
    out[out >= ENT_ID_START] = UNK_ENT
    return out


def _sample_action_schedule(rng: np.random.Generator) -> np.ndarray:
    """Sample 6 distinct actions where steps 0..1 cover >=3 traits and 0..2 cover all 4."""
    while True:
        perm = rng.permutation(N_ACTIONS)[:T_STEPS]
        t01 = set(ACTION_PAIRS[int(perm[0])]) | set(ACTION_PAIRS[int(perm[1])])
        if len(t01) < 3:
            continue
        t012 = t01 | set(ACTION_PAIRS[int(perm[2])])
        if len(t012) == N_TRAITS:
            return perm.astype(np.int64)


def _render_clause(
    ent_tok_id: int,
    state: int,
    action: int,
    template: int,
    mod1: int,
    mod2: int,
) -> np.ndarray:
    s0, s1 = STATE_PAIR_IDS[int(state)]
    a0, a1 = ACTION_PAIR_IDS[int(action)]
    if template == 0:
        seq = [TOK_ENT, ent_tok_id, mod1, TOK_OBS, s0, s1, TOK_ACT, a0, a1, mod2]
    elif template == 1:
        seq = [mod1, TOK_OBS, s0, s1, TOK_ENT, ent_tok_id, TOK_ACT, a0, a1, mod2]
    elif template == 2:
        seq = [TOK_ACT, a0, a1, mod1, TOK_ENT, ent_tok_id, TOK_OBS, s0, s1, mod2]
    elif template == 3:
        seq = [TOK_ENT, ent_tok_id, TOK_ACT, a0, a1, mod1, TOK_OBS, s0, s1, mod2]
    elif template == 4:
        seq = [mod1, TOK_ACT, a0, a1, TOK_OBS, s0, s1, TOK_ENT, ent_tok_id, mod2]
    elif template == 5:
        seq = [TOK_OBS, s0, s1, mod1, TOK_ACT, a0, a1, mod2, TOK_ENT, ent_tok_id]
    else:
        raise ValueError(f"Unknown template {template}")
    arr = np.full((MAX_LEN,), PAD, dtype=np.int64)
    arr[: len(seq)] = np.asarray(seq, dtype=np.int64)
    return arr


def _step_transition(
    state: int,
    action: int,
    traits: tuple[int, int, int, int],
    is_physics: bool,
    rng: np.random.Generator,
) -> int:
    if is_physics:
        i, j = ACTION_PAIRS[int(action)]
        code = 2 * int(traits[i]) + int(traits[j])
    else:
        code = int(rng.integers(0, 4))
    delta = ACTION_OFFSETS[int(action)][code]
    return int((int(state) + delta) % N_STATES)


@dataclass
class PhysicsSplit:
    name: str
    p1_tokens: np.ndarray  # [N, T, L]
    p2_tokens: np.ndarray  # [N, T, L]
    p1_states: np.ndarray  # [N, T]
    p2_states: np.ndarray  # [N, T]
    p1_actions: np.ndarray  # [N, T]
    p2_actions: np.ndarray  # [N, T]
    p1_targets: np.ndarray  # [N, T]
    p2_targets: np.ndarray  # [N, T]
    entity_tok_ids: np.ndarray  # [N]
    entity_local_ids: np.ndarray  # [N] (0..23 for train, unique local idx per split)
    traits: np.ndarray  # [N, 4]
    is_physics: np.ndarray  # [N] bool
    is_train_ent: np.ndarray  # [N] bool
    group_ids: np.ndarray  # [N] (0=train/seen, 1=held_seen/val_seen, 2=held_novel, 3=noise)


@dataclass
class LatentPhysicsBundle:
    seed: int
    world_sha: str
    vocab_size: int
    train: PhysicsSplit
    val_seen: PhysicsSplit
    val_noise: PhysicsSplit
    test_seen: PhysicsSplit
    test_held_seen: PhysicsSplit
    test_held_novel: PhysicsSplit
    test_noise: PhysicsSplit
    train_entity_traits: np.ndarray


def _generate_split(
    name: str,
    specs: list[dict[str, Any]],
    pairs_per_entity: int,
    templates: tuple[int, ...],
    group_id: int,
    is_train_ent: bool,
    rng: np.random.Generator,
) -> PhysicsSplit:
    n = len(specs) * int(pairs_per_entity)
    p1_tokens = np.zeros((n, T_STEPS, MAX_LEN), dtype=np.int64)
    p2_tokens = np.zeros((n, T_STEPS, MAX_LEN), dtype=np.int64)
    p1_states = np.zeros((n, T_STEPS), dtype=np.int64)
    p2_states = np.zeros((n, T_STEPS), dtype=np.int64)
    p1_actions = np.zeros((n, T_STEPS), dtype=np.int64)
    p2_actions = np.zeros((n, T_STEPS), dtype=np.int64)
    p1_targets = np.zeros((n, T_STEPS), dtype=np.int64)
    p2_targets = np.zeros((n, T_STEPS), dtype=np.int64)
    entity_tok_ids = np.zeros((n,), dtype=np.int64)
    entity_local_ids = np.zeros((n,), dtype=np.int64)
    traits = np.zeros((n, N_TRAITS), dtype=np.int64)
    is_physics = np.zeros((n,), dtype=bool)
    is_train_arr = np.full((n,), bool(is_train_ent), dtype=bool)
    group_ids = np.full((n,), int(group_id), dtype=np.int64)

    idx = 0
    for spec in specs:
        ent_tok = int(spec["tok_id"])
        ent_local = int(spec["local_idx"])
        ent_traits = tuple(int(x) for x in spec["traits"])
        phys = bool(spec["is_physics"])
        for _ in range(int(pairs_per_entity)):
            for p_idx, (tok_arr, st_arr, ac_arr, tgt_arr) in enumerate(
                (
                    (p1_tokens, p1_states, p1_actions, p1_targets),
                    (p2_tokens, p2_states, p2_actions, p2_targets),
                )
            ):
                s = int(rng.integers(0, N_STATES))
                actions = _sample_action_schedule(rng)
                for t in range(T_STEPS):
                    a = int(actions[t])
                    tpl = int(templates[int(rng.integers(0, len(templates)))])
                    m1 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
                    m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
                    st_arr[idx, t] = s
                    ac_arr[idx, t] = a
                    tok_arr[idx, t] = _render_clause(ent_tok, s, a, tpl, m1, m2)
                    s_next = _step_transition(s, a, ent_traits, phys, rng)
                    tgt_arr[idx, t] = s_next
                    s = s_next
            entity_tok_ids[idx] = ent_tok
            entity_local_ids[idx] = ent_local
            traits[idx] = np.asarray(ent_traits, dtype=np.int64)
            is_physics[idx] = phys
            idx += 1

    return PhysicsSplit(
        name=name,
        p1_tokens=p1_tokens,
        p2_tokens=p2_tokens,
        p1_states=p1_states,
        p2_states=p2_states,
        p1_actions=p1_actions,
        p2_actions=p2_actions,
        p1_targets=p1_targets,
        p2_targets=p2_targets,
        entity_tok_ids=entity_tok_ids,
        entity_local_ids=entity_local_ids,
        traits=traits,
        is_physics=is_physics,
        is_train_ent=is_train_arr,
        group_ids=group_ids,
    )


def build_dataset(seed: int, strict_sha: bool = True) -> LatentPhysicsBundle:
    sha = assert_world_sha() if strict_sha else world_sha256()
    rng = np.random.default_rng(int(seed) * 1000003 + 424242)

    train = _generate_split(
        name="train",
        specs=ENTITY_SPECS["train"],
        pairs_per_entity=100,  # 24 * 100 = 2400 linked pairs (4800 paragraphs)
        templates=TRAIN_TEMPLATES,
        group_id=0,
        is_train_ent=True,
        rng=rng,
    )
    val_seen = _generate_split(
        name="val_seen",
        specs=ENTITY_SPECS["val_seen"],
        pairs_per_entity=8,  # 64 linked pairs
        templates=HELD_TEMPLATES,
        group_id=1,
        is_train_ent=False,
        rng=rng,
    )
    val_noise = _generate_split(
        name="val_noise",
        specs=ENTITY_SPECS["val_noise"],
        pairs_per_entity=8,  # 64 linked pairs
        templates=HELD_TEMPLATES,
        group_id=3,
        is_train_ent=False,
        rng=rng,
    )
    test_seen = _generate_split(
        name="test_seen",
        specs=ENTITY_SPECS["train"],
        pairs_per_entity=4,  # 24 * 4 = 96 linked pairs
        templates=HELD_TEMPLATES,
        group_id=0,
        is_train_ent=True,
        rng=rng,
    )
    test_held_seen = _generate_split(
        name="test_held_seen",
        specs=ENTITY_SPECS["held_seen"],
        pairs_per_entity=16,  # 8 * 16 = 128 linked pairs
        templates=HELD_TEMPLATES,
        group_id=1,
        is_train_ent=False,
        rng=rng,
    )
    test_held_novel = _generate_split(
        name="test_held_novel",
        specs=ENTITY_SPECS["held_novel"],
        pairs_per_entity=16,  # 8 * 16 = 128 linked pairs
        templates=HELD_TEMPLATES,
        group_id=2,
        is_train_ent=False,
        rng=rng,
    )
    test_noise = _generate_split(
        name="test_noise",
        specs=ENTITY_SPECS["test_noise"],
        pairs_per_entity=16,  # 8 * 16 = 128 linked pairs
        templates=HELD_TEMPLATES,
        group_id=3,
        is_train_ent=False,
        rng=rng,
    )
    return LatentPhysicsBundle(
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
        train_entity_traits=TRAIN_ENTITY_TRAITS.copy(),
    )
