"""Compositional relational prose for the stage-1 encoder bridge.

A clause is 18 tokens. The subject noun sits at index 8. A shared marker
sits at a role-dependent index. Everything else is phrasing: a template
frame, a function-word shift, two distractor adjectives, and one distractor
noun drawn from the train nouns. The law is not a token.

Held nouns 24-31 and frame tokens 4 and 5 never appear in a train clause.
"""

from __future__ import annotations

import numpy as np

N_SLOTS = 16
N_NOUNS = 32
N_TRAIN_NOUNS = 24
HELD_START = 24
D_MU = 48
D_SIGMA = 16
D_MODEL = 64
CLAUSE_LEN = 18
N_CLAUSES = 4
N_TARGETS = 5
SUBJECT = 8
FRAME_POS = 17

PAD = 0
NOUN0 = 1
MARK = 33
ADJ0 = 34
N_ADJ = 24
FW0 = 58
N_FW = 6
FRAME0 = 64
N_FRAME = 6
VOCAB = 70

LAWS = ("plus1", "plus3", "mirror", "stay")
TRAIN_TEMPLATES = (0, 1, 2, 3)
HELD_TEMPLATES = (4, 5)


def noun_id(noun: int) -> int:
    return NOUN0 + int(noun)


def held_token_ids() -> list[int]:
    ids = [noun_id(n) for n in range(HELD_START, N_NOUNS)]
    ids.extend(FRAME0 + t for t in HELD_TEMPLATES)
    return ids


def apply_law(law: str, slot: int) -> int:
    slot = int(slot)
    if law == "plus1":
        return (slot + 1) % N_SLOTS
    if law == "plus3":
        return (slot + 3) % N_SLOTS
    if law == "mirror":
        return (-slot) % N_SLOTS
    if law == "stay":
        return slot
    raise ValueError(law)


def roll_roles(law: str, start: int, n: int = N_TARGETS) -> np.ndarray:
    roles = np.empty(n, dtype=np.int64)
    slot = int(start)
    for step in range(n):
        roles[step] = slot
        slot = apply_law(law, slot)
    return roles


def mark_pos(role: int) -> int:
    role = int(role)
    return role if role < SUBJECT else role + 1


def memoryless_mixture() -> float:
    """Uniform law mixture's mass on the true next role, averaged over slots and laws.

    Mirror and stay land on the same role at slots 0 and 8, so those two laws
    share mass 1/2 there. The mean is 17/64.
    """
    total = 0.0
    count = 0
    for slot in range(N_SLOTS):
        nexts = [apply_law(law, slot) for law in LAWS]
        for nxt in nexts:
            total += nexts.count(nxt) / float(len(LAWS))
            count += 1
    return total / float(count)


def role_codes() -> np.ndarray:
    theta = 2.0 * np.pi * np.arange(N_SLOTS) / float(N_SLOTS)
    circle = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    codes = np.zeros((N_SLOTS, D_SIGMA), dtype=np.float64)
    codes[:, :2] = circle
    return codes


def cabinet_codes(seed: int) -> np.ndarray:
    """Orthonormal train cabinets in the mu subspace. Held nouns have no row."""
    rng = np.random.default_rng(seed)
    draw = rng.normal(size=(D_MU, N_TRAIN_NOUNS))
    q, _ = np.linalg.qr(draw)
    return np.ascontiguousarray(q[:, :N_TRAIN_NOUNS].T, dtype=np.float64)


def render(
    noun: int,
    role: int,
    template: int,
    adj_a: int,
    adj_b: int,
    distractor: int,
) -> np.ndarray:
    tokens = np.empty(CLAUSE_LEN, dtype=np.int64)
    tokens[FRAME_POS] = FRAME0 + int(template)
    tokens[SUBJECT] = noun_id(noun)
    mark = mark_pos(role)
    tokens[mark] = MARK
    free = [i for i in range(CLAUSE_LEN) if i not in (SUBJECT, FRAME_POS, mark)]
    for j, index in enumerate(free):
        tokens[index] = FW0 + (j + int(template)) % N_FW
    tokens[free[0]] = ADJ0 + int(adj_a)
    tokens[free[1]] = ADJ0 + int(adj_b)
    tokens[free[-1]] = noun_id(distractor)
    return tokens


def render_spike(template: int, adj: int, shift: int) -> np.ndarray:
    """One adjective in a frame with no subject noun and no marker."""
    tokens = np.empty(CLAUSE_LEN, dtype=np.int64)
    for index in range(CLAUSE_LEN):
        tokens[index] = FW0 + (index + int(shift) + int(template)) % N_FW
    tokens[FRAME_POS] = FRAME0 + int(template) if template in TRAIN_TEMPLATES else FW0
    tokens[int(adj) % CLAUSE_LEN] = ADJ0 + int(adj)
    return tokens


def _distractor(rng: np.random.Generator, noun: int) -> int:
    choice = int(rng.integers(0, N_TRAIN_NOUNS - 1))
    if choice >= int(noun) and int(noun) < N_TRAIN_NOUNS:
        choice += 1
    return choice % N_TRAIN_NOUNS


def make_episode(
    rng: np.random.Generator,
    noun: int,
    start: int,
    law: str,
    template: int,
) -> dict:
    roles = roll_roles(law, start, N_TARGETS)
    tokens = np.empty((N_CLAUSES, CLAUSE_LEN), dtype=np.int64)
    for step in range(N_CLAUSES):
        tokens[step] = render(
            noun,
            int(roles[step]),
            template,
            int(rng.integers(0, N_ADJ)),
            int(rng.integers(0, N_ADJ)),
            _distractor(rng, noun),
        )
    return {
        "tokens": tokens,
        "roles": roles,
        "noun": int(noun),
        "law": law,
        "template": int(template),
    }


def train_epoch(seed: int, epoch: int) -> list[dict]:
    rng = np.random.default_rng([seed, 11, epoch])
    episodes = []
    for noun in range(N_TRAIN_NOUNS):
        for start in range(N_SLOTS):
            for law in LAWS:
                template = int(rng.choice(TRAIN_TEMPLATES))
                episodes.append(make_episode(rng, noun, start, law, template))
    rng.shuffle(episodes)
    return episodes


def grid(
    seed: int,
    stream: int,
    nouns: range,
    templates: tuple[int, ...],
) -> list[dict]:
    rng = np.random.default_rng([seed, stream])
    episodes = []
    for noun in nouns:
        for start in range(N_SLOTS):
            for law in LAWS:
                for template in templates:
                    episodes.append(make_episode(rng, int(noun), start, law, int(template)))
    return episodes


def held_eval(seed: int) -> list[dict]:
    return grid(seed, 2, range(HELD_START, N_NOUNS), HELD_TEMPLATES)


def seen_eval(seed: int) -> list[dict]:
    return grid(seed, 6, range(0, 8), HELD_TEMPLATES)


def iid_eval(seed: int) -> list[dict]:
    """Each clause draws a fresh law. The surface role follows that draw."""
    rng = np.random.default_rng([seed, 4])
    episodes = []
    for noun in range(HELD_START, N_NOUNS):
        for start in range(N_SLOTS):
            roles = np.empty(N_TARGETS, dtype=np.int64)
            slot = start
            tokens = np.empty((N_CLAUSES, CLAUSE_LEN), dtype=np.int64)
            for step in range(N_TARGETS):
                roles[step] = slot
                law = LAWS[int(rng.integers(0, len(LAWS)))]
                if step < N_CLAUSES:
                    tokens[step] = render(
                        noun,
                        slot,
                        int(rng.choice(HELD_TEMPLATES)),
                        int(rng.integers(0, N_ADJ)),
                        int(rng.integers(0, N_ADJ)),
                        _distractor(rng, noun),
                    )
                slot = apply_law(law, slot)
            episodes.append(
                {
                    "tokens": tokens,
                    "roles": roles,
                    "noun": noun,
                    "law": "iid",
                    "template": -1,
                }
            )
    return episodes


def scramble(episodes: list[dict], seed: int) -> list[dict]:
    rng = np.random.default_rng([seed, 3])
    movable = [i for i in range(CLAUSE_LEN) if i != SUBJECT]
    out = []
    for episode in episodes:
        tokens = episode["tokens"].copy()
        for step in range(N_CLAUSES):
            moved = tokens[step, movable].copy()
            tokens[step, movable] = moved[rng.permutation(len(movable))]
        clone = dict(episode)
        clone["tokens"] = tokens
        out.append(clone)
    return out


def fixed_pair(noun_a: int, noun_b: int, template: int, role: int) -> tuple[np.ndarray, np.ndarray]:
    """Same adjectives, same distractor, same template and role. Noun is the only change."""
    distractor = 2 if noun_a == 1 or noun_b == 1 else 1
    return (
        render(noun_a, role, template, 0, 1, distractor),
        render(noun_b, role, template, 0, 1, distractor),
    )


def birth_grid() -> list[tuple[int, int, int, np.ndarray]]:
    """Held noun x held template x role, fixed adjectives. Returns rows of (noun, template, role, tokens)."""
    rows = []
    for noun in range(HELD_START, N_NOUNS):
        for template in HELD_TEMPLATES:
            for role in range(N_SLOTS):
                rows.append((noun, template, role, render(noun, role, template, 0, 1, 1)))
    return rows


def train_birth_grid() -> list[tuple[int, int, int, np.ndarray]]:
    rows = []
    for noun in range(8):
        for template in TRAIN_TEMPLATES[:2]:
            for role in range(N_SLOTS):
                rows.append((noun, template, role, render(noun, role, template, 0, 1, 2)))
    return rows


def spike_clauses() -> list[tuple[int, np.ndarray]]:
    rows = []
    for adj in range(N_ADJ):
        for shift in range(3):
            rows.append((adj, render_spike(shift % 4, adj, shift)))
    return rows


def contains_held(tokens: np.ndarray) -> bool:
    banned = set(held_token_ids())
    flat = tokens.reshape(-1)
    return any(int(tok) in banned for tok in flat)


def soft_mass(plane: np.ndarray, true_role: int, codes: np.ndarray, temp: float) -> tuple[float, int]:
    """Distance softmax over the 16 role circles. plane is (2,), codes is (16, 2) or (16, d)."""
    target = codes[:, :2]
    delta = target - plane.reshape(1, 2)
    dist = np.sum(delta * delta, axis=1)
    score = -dist / temp
    score = score - np.max(score)
    weights = np.exp(score)
    weights = weights / np.sum(weights)
    pred = int(np.argmin(dist))
    return float(weights[int(true_role)]), pred


def nearest_role(plane: np.ndarray, codes: np.ndarray) -> int:
    target = codes[:, :2]
    dist = np.sum((target - plane.reshape(1, 2)) ** 2, axis=1)
    return int(np.argmin(dist))


def implied_law(current: int, predicted: int, true_law: str) -> int:
    matches = [law for law in LAWS if apply_law(law, current) == int(predicted)]
    if not matches:
        return 0
    return int(matches[0] == true_law)
