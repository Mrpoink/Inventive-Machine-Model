"""Non-multiset relational prose for Stage 2-World.

Roles are a product of lexical cue family and syntactic order/voice. Clause
length varies. The subject moves. Same-family roles share a token bag and
differ only in order, so bag-of-words and single-index hashing both fail.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

import numpy as np

N_SLOTS = 16
N_NOUNS = 32
N_TRAIN_NOUNS = 24
HELD_START = 24
D_MU = 48
D_SIGMA = 16
D_MODEL = 64
N_CLAUSES = 4
N_TARGETS = 5
MIN_LEN = 10
MAX_LEN = 22
N_LEX_FAMILIES = 4
N_SYNTAX = 4

PAD = 0
NOUN0 = 1
ADJ0 = 33
N_ADJ = 24
FW0 = 57
N_FW = 8
FRAME0 = 65
N_FRAME = 6
LEX0 = 71
N_LEX_MARKERS = 8
IT = 79
THERE = 80
WAS = 81
BEEN = 82
VOCAB = 83

LAWS = ("plus1", "plus3", "mirror", "stay")
TRAIN_TEMPLATES = (0, 1, 2, 3)
HELD_TEMPLATES = (4, 5)
DISTRACTOR_REGIMES = ("fixed_distractor", "random_distractor", "adversarial_distractor")

# Train subject positions: kill the Index-8 crutch.
TRAIN_SUBJECT_POSITIONS = (1, 2, 3, 4, 5, 6, 7, 8)
# Held templates use positions that pair with held frames.
HELD_SUBJECT_POSITIONS = (2, 5, 9, 11)

SYNTAX_ACTIVE = 0
SYNTAX_PASSIVE = 1
SYNTAX_FRONTED = 2
SYNTAX_RELATIVE = 3


def noun_id(noun: int) -> int:
    return NOUN0 + int(noun)


def lex_markers(family: int) -> tuple[int, int]:
    base = LEX0 + 2 * int(family)
    return base, base + 1


def role_parts(role: int) -> tuple[int, int]:
    role = int(role)
    return role // N_SYNTAX, role % N_SYNTAX


def compose_role(family: int, syntax: int) -> int:
    return int(family) * N_SYNTAX + int(syntax)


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


def memoryless_mixture() -> float:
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
    rng = np.random.default_rng(seed)
    draw = rng.normal(size=(D_MU, N_TRAIN_NOUNS))
    q, _ = np.linalg.qr(draw)
    return np.ascontiguousarray(q[:, :N_TRAIN_NOUNS].T, dtype=np.float64)


def _clause_length(template: int, syntax: int) -> int:
    # Deterministic lengths in [10, 22] from template and syntax.
    length = MIN_LEN + ((int(template) * 3 + int(syntax) * 2) % (MAX_LEN - MIN_LEN + 1))
    # Need room for subject, frame, two markers, and at least one free slot.
    return int(max(length, 12))


def _subject_index(template: int, syntax: int, length: int) -> int:
    if int(template) in HELD_TEMPLATES:
        pool = HELD_SUBJECT_POSITIONS
    else:
        pool = TRAIN_SUBJECT_POSITIONS
    # Keep >=1 open slot before (for passive/fronted) and >=2 open slots after
    # before the final frame token, so both markers always fit.
    candidates = [p for p in pool if 1 <= int(p) <= length - 4]
    if not candidates:
        candidates = [max(1, min(2, length - 4))]
    return int(candidates[(int(template) * N_SYNTAX + int(syntax)) % len(candidates)])


def _fill_function_words(tokens: np.ndarray, template: int, open_slots: list[int]) -> None:
    for j, index in enumerate(open_slots):
        tokens[index] = FW0 + (j + int(template)) % N_FW


def _place_markers(
    tokens: np.ndarray,
    subject: int,
    family: int,
    syntax: int,
    open_slots: list[int],
) -> tuple[int, int]:
    """Place the two lexical markers. Relative order vs subject encodes syntax."""
    mark_a, mark_b = lex_markers(family)
    before = [i for i in open_slots if i < subject]
    after = [i for i in open_slots if i > subject]
    # Guarantee at least two distinct open slots overall.
    if len(open_slots) < 2:
        raise ValueError("clause too short for two markers")
    if not after:
        # Steal the latest open slot after subject if possible by shifting subject earlier.
        after = [open_slots[-1]] if open_slots[-1] > subject else []
    if not before:
        before = [open_slots[0]] if open_slots[0] < subject else []

    def two_after() -> tuple[int, int]:
        if len(after) >= 2:
            return after[0], after[1]
        # Borrow one before-slot as a trailing marker only if needed for ACTIVE/RELATIVE.
        if len(after) == 1 and before:
            return after[0], before[-1]
        return open_slots[-2], open_slots[-1]

    if syntax == SYNTAX_ACTIVE:
        # subject ... mark_a ... mark_b  (prefer both after; fall back keeps a before b by index sort)
        ia, ib = two_after()
        if ia > ib:
            ia, ib = ib, ia
        # If a borrowed before-slot ended up before subject, force both after via open_slots after subject
        # or the last two open slots sorted.
        if ia < subject or ib < subject:
            candidates = [i for i in open_slots if i > subject]
            if len(candidates) >= 2:
                ia, ib = candidates[0], candidates[1]
            else:
                pair = sorted(open_slots)[-2:]
                ia, ib = pair[0], pair[1]
        tokens[ia] = mark_a
        tokens[ib] = mark_b
        return ia, ib
    if syntax == SYNTAX_PASSIVE:
        # mark_a ... subject ... mark_b
        if before and after:
            ia, ib = before[-1], after[0]
        else:
            pair = sorted(open_slots)
            ia, ib = pair[0], pair[-1]
            if not (ia < subject < ib):
                # Keep straddling as best-effort on short clauses.
                ia, ib = pair[0], pair[-1]
        tokens[ia] = mark_a
        tokens[ib] = mark_b
        return ia, ib
    if syntax == SYNTAX_FRONTED:
        # mark_b ... subject ... mark_a
        if before and after:
            ib, ia = before[0], after[0]
        else:
            pair = sorted(open_slots)
            ib, ia = pair[0], pair[-1]
        tokens[ib] = mark_b
        tokens[ia] = mark_a
        return ia, ib
    if syntax == SYNTAX_RELATIVE:
        # subject ... mark_b ... mark_a
        ia, ib = two_after()
        # Want mark_b then mark_a after subject: ib < ia, both after when possible.
        first, second = (ia, ib) if ia < ib else (ib, ia)
        tokens[first] = mark_b
        tokens[second] = mark_a
        return second, first
    raise ValueError(syntax)


def _distractor_choice(
    rng: np.random.Generator,
    noun: int,
    regime: str,
) -> tuple[int, int, int]:
    """Return (distractor_noun, adj_a, adj_b)."""
    if regime == "fixed_distractor":
        distractor = 1 if int(noun) != 1 else 2
        return distractor, 0, 1
    if regime == "random_distractor":
        choice = int(rng.integers(0, N_TRAIN_NOUNS - 1))
        if choice >= int(noun) and int(noun) < N_TRAIN_NOUNS:
            choice += 1
        distractor = choice % N_TRAIN_NOUNS
        return distractor, int(rng.integers(0, N_ADJ)), int(rng.integers(0, N_ADJ))
    if regime == "adversarial_distractor":
        # Seen noun in a prominent non-subject slot, random modifiers.
        if int(noun) >= HELD_START:
            distractor = int(rng.integers(0, N_TRAIN_NOUNS))
        else:
            # Prefer a different train noun; still seen.
            choice = int(rng.integers(0, N_TRAIN_NOUNS - 1))
            if choice >= int(noun):
                choice += 1
            distractor = choice % N_TRAIN_NOUNS
        return distractor, int(rng.integers(0, N_ADJ)), int(rng.integers(0, N_ADJ))
    raise ValueError(regime)


def render(
    noun: int,
    role: int,
    template: int,
    adj_a: int,
    adj_b: int,
    distractor: int,
    regime: str = "fixed_distractor",
) -> dict:
    family, syntax = role_parts(role)
    length = _clause_length(template, syntax)
    subject = _subject_index(template, syntax, length)
    tokens = np.full(length, PAD, dtype=np.int64)
    tokens[subject] = noun_id(noun)
    frame_pos = length - 1
    tokens[frame_pos] = FRAME0 + int(template)

    open_slots = [i for i in range(length) if i not in (subject, frame_pos)]
    mark_a_pos, mark_b_pos = _place_markers(tokens, subject, family, syntax, open_slots)
    used = {subject, frame_pos, mark_a_pos, mark_b_pos}
    free = [i for i in open_slots if i not in used]
    _fill_function_words(tokens, template, free)

    # Adjectives and distractor noun on free slots (non-subject).
    if free:
        tokens[free[0]] = ADJ0 + int(adj_a)
    if len(free) > 1:
        tokens[free[1]] = ADJ0 + int(adj_b)
    # Distractor always after the subject so the leftmost noun is the subject.
    after_free = [i for i in free[2:] if i > subject]
    if after_free:
        tokens[after_free[0]] = noun_id(distractor)
    elif len(free) > 2:
        # Fall back only if the clause has no post-subject free slot; skip distractor.
        pass

    return {
        "tokens": tokens,
        "length": int(length),
        "subject_index": int(subject),
        "mark_a_index": int(mark_a_pos),
        "mark_b_index": int(mark_b_pos),
        "family": int(family),
        "syntax": int(syntax),
        "role": int(role),
        "noun": int(noun),
        "template": int(template),
        "regime": regime,
        "distractor": int(distractor),
        "adj_a": int(adj_a),
        "adj_b": int(adj_b),
    }


def render_clause(
    noun: int,
    role: int,
    template: int,
    adj_a: int,
    adj_b: int,
    distractor: int,
    regime: str = "fixed_distractor",
) -> np.ndarray:
    return render(noun, role, template, adj_a, adj_b, distractor, regime)["tokens"]


def oracle_role(tokens: np.ndarray) -> int:
    """Exact rule: lexical family from markers, syntax from marker/subject order."""
    tokens = np.asarray(tokens, dtype=np.int64).reshape(-1)
    noun_positions = [i for i, t in enumerate(tokens) if NOUN0 <= int(t) < NOUN0 + N_NOUNS]
    if not noun_positions:
        raise ValueError("no noun")
    # Subject is the leftmost noun; distractors are generated after it.
    subject = noun_positions[0]

    family = None
    pos_a = pos_b = None
    for fam in range(N_LEX_FAMILIES):
        a, b = lex_markers(fam)
        locs_a = [i for i, t in enumerate(tokens) if int(t) == a]
        locs_b = [i for i, t in enumerate(tokens) if int(t) == b]
        if locs_a and locs_b:
            family = fam
            pos_a = locs_a[0]
            pos_b = locs_b[0]
            break
    if family is None or pos_a is None or pos_b is None:
        raise ValueError("missing lexical markers")

    a_before = pos_a < subject
    b_before = pos_b < subject
    a_before_b = pos_a < pos_b

    if (not a_before) and (not b_before) and a_before_b:
        syntax = SYNTAX_ACTIVE
    elif a_before and (not b_before):
        syntax = SYNTAX_PASSIVE
    elif b_before and (not a_before):
        syntax = SYNTAX_FRONTED
    elif (not a_before) and (not b_before) and (not a_before_b):
        syntax = SYNTAX_RELATIVE
    else:
        syntax = SYNTAX_PASSIVE if a_before_b else SYNTAX_FRONTED
    return compose_role(family, syntax)


def invert_syntax(syntax: int) -> int:
    """Pairwise invert: ACTIVE↔PASSIVE, FRONTED↔RELATIVE."""
    syntax = int(syntax)
    if syntax == SYNTAX_ACTIVE:
        return SYNTAX_PASSIVE
    if syntax == SYNTAX_PASSIVE:
        return SYNTAX_ACTIVE
    if syntax == SYNTAX_FRONTED:
        return SYNTAX_RELATIVE
    if syntax == SYNTAX_RELATIVE:
        return SYNTAX_FRONTED
    raise ValueError(syntax)


def cue_swap_pair(
    noun: int,
    role: int,
    template: int,
    adj_a: int = 0,
    adj_b: int = 1,
    distractor: int = 1,
) -> tuple[dict, dict]:
    """Same lexical cues, inverted syntax/voice. Multiset of cue tokens identical."""
    family, syntax = role_parts(role)
    other = compose_role(family, invert_syntax(syntax))
    left = render(noun, role, template, adj_a, adj_b, distractor, "fixed_distractor")
    right = render(noun, other, template, adj_a, adj_b, distractor, "fixed_distractor")
    return left, right


def lexical_cue_multiset(tokens: np.ndarray) -> Counter:
    tokens = np.asarray(tokens, dtype=np.int64).reshape(-1)
    cues = []
    for fam in range(N_LEX_FAMILIES):
        a, b = lex_markers(fam)
        cues.extend(int(t) for t in tokens if int(t) in (a, b))
    return Counter(cues)


def render_spike(template: int, adj: int, shift: int) -> np.ndarray:
    """Modifier-only clause: no subject noun, no role markers."""
    length = MIN_LEN + (int(template) + int(shift)) % (MAX_LEN - MIN_LEN + 1)
    tokens = np.empty(length, dtype=np.int64)
    for index in range(length):
        tokens[index] = FW0 + (index + int(shift) + int(template)) % N_FW
    # Keep held frames out of train spikes when template is held.
    if int(template) in TRAIN_TEMPLATES:
        tokens[length - 1] = FRAME0 + int(template)
    else:
        tokens[length - 1] = FW0 + (int(template) % N_FW)
    tokens[int(adj) % (length - 1)] = ADJ0 + int(adj)
    return tokens


def render_expletive(template: int, adj: int, shift: int, held_modifiers: bool = False) -> np.ndarray:
    """Expletive-context negative: 'it/there was ...' with modifiers only."""
    length = MIN_LEN + (int(template) * 2 + int(shift)) % (MAX_LEN - MIN_LEN + 1)
    tokens = np.full(length, FW0, dtype=np.int64)
    tokens[0] = IT if (shift % 2 == 0) else THERE
    tokens[1] = WAS
    tokens[2] = BEEN
    adj_token = ADJ0 + int(adj)
    if held_modifiers:
        # Held-modifier stress: still an adjective id, but drawn from high band.
        adj_token = ADJ0 + (N_ADJ // 2 + (int(adj) % (N_ADJ // 2)))
    tokens[3] = adj_token
    for index in range(4, length - 1):
        tokens[index] = FW0 + (index + int(shift)) % N_FW
    if int(template) in TRAIN_TEMPLATES:
        tokens[length - 1] = FRAME0 + int(template)
    else:
        tokens[length - 1] = FW0 + (int(template) % N_FW)
    return tokens


def render_subjectless_train(template: int, adj_a: int, adj_b: int, shift: int) -> np.ndarray:
    """Subjectless train negative: strictly train vocab, no held tokens."""
    assert int(template) in TRAIN_TEMPLATES
    length = MIN_LEN + (int(template) + int(shift)) % (MAX_LEN - MIN_LEN + 1)
    tokens = np.empty(length, dtype=np.int64)
    for index in range(length):
        tokens[index] = FW0 + (index + int(shift)) % N_FW
    tokens[length - 1] = FRAME0 + int(template)
    tokens[1] = ADJ0 + int(adj_a) % N_ADJ
    tokens[2] = ADJ0 + int(adj_b) % N_ADJ
    return tokens


def make_episode(
    rng: np.random.Generator,
    noun: int,
    start: int,
    law: str,
    template: int,
    regime: str = "fixed_distractor",
) -> dict:
    roles = roll_roles(law, start, N_TARGETS)
    clauses = []
    subject_indices = []
    lengths = []
    for step in range(N_CLAUSES):
        distractor, adj_a, adj_b = _distractor_choice(rng, noun, regime)
        # Adversarial held-noun case: optionally inject a second unseen noun as distractor.
        if regime == "adversarial_distractor" and int(noun) >= HELD_START and (step % 2 == 1):
            other = HELD_START + ((int(noun) - HELD_START + 1) % (N_NOUNS - HELD_START))
            distractor = other
        clause = render(noun, int(roles[step]), template, adj_a, adj_b, distractor, regime)
        clauses.append(clause["tokens"])
        subject_indices.append(clause["subject_index"])
        lengths.append(clause["length"])
    return {
        "tokens": clauses,
        "roles": roles,
        "noun": int(noun),
        "law": law,
        "template": int(template),
        "regime": regime,
        "subject_indices": np.asarray(subject_indices, dtype=np.int64),
        "lengths": np.asarray(lengths, dtype=np.int64),
    }


def train_epoch(seed: int, epoch: int, regime: str = "fixed_distractor") -> list[dict]:
    rng = np.random.default_rng([seed, 11, epoch])
    episodes = []
    for noun in range(N_TRAIN_NOUNS):
        for start in range(N_SLOTS):
            for law in LAWS:
                template = int(rng.choice(TRAIN_TEMPLATES))
                episodes.append(make_episode(rng, noun, start, law, template, regime))
    rng.shuffle(episodes)
    return episodes


def grid(
    seed: int,
    stream: int,
    nouns: Iterable[int],
    templates: tuple[int, ...],
    regime: str = "fixed_distractor",
) -> list[dict]:
    rng = np.random.default_rng([seed, stream])
    episodes = []
    for noun in nouns:
        for start in range(N_SLOTS):
            for law in LAWS:
                for template in templates:
                    episodes.append(make_episode(rng, int(noun), start, law, int(template), regime))
    return episodes


def held_eval(seed: int, regime: str = "fixed_distractor") -> list[dict]:
    return grid(seed, 2, range(HELD_START, N_NOUNS), HELD_TEMPLATES, regime)


def seen_eval(seed: int, regime: str = "fixed_distractor") -> list[dict]:
    return grid(seed, 6, range(0, 8), HELD_TEMPLATES, regime)


def iid_eval(seed: int, regime: str = "fixed_distractor") -> list[dict]:
    rng = np.random.default_rng([seed, 4])
    episodes = []
    for noun in range(HELD_START, N_NOUNS):
        for start in range(N_SLOTS):
            roles = np.empty(N_TARGETS, dtype=np.int64)
            slot = start
            clauses = []
            subject_indices = []
            lengths = []
            for step in range(N_TARGETS):
                roles[step] = slot
                law = LAWS[int(rng.integers(0, len(LAWS)))]
                if step < N_CLAUSES:
                    template = int(rng.choice(HELD_TEMPLATES))
                    distractor, adj_a, adj_b = _distractor_choice(rng, noun, regime)
                    clause = render(noun, slot, template, adj_a, adj_b, distractor, regime)
                    clauses.append(clause["tokens"])
                    subject_indices.append(clause["subject_index"])
                    lengths.append(clause["length"])
                slot = apply_law(law, slot)
            episodes.append(
                {
                    "tokens": clauses,
                    "roles": roles,
                    "noun": noun,
                    "law": "iid",
                    "template": -1,
                    "regime": regime,
                    "subject_indices": np.asarray(subject_indices, dtype=np.int64),
                    "lengths": np.asarray(lengths, dtype=np.int64),
                }
            )
    return episodes


def scramble(episodes: list[dict], seed: int) -> list[dict]:
    """Permute non-subject tokens; keep the subject token wherever it sits."""
    rng = np.random.default_rng([seed, 3])
    out = []
    for episode in episodes:
        clauses = []
        for step, tokens in enumerate(episode["tokens"]):
            tokens = np.asarray(tokens, dtype=np.int64).copy()
            subject = int(episode["subject_indices"][step])
            movable = [i for i in range(len(tokens)) if i != subject]
            moved = tokens[movable].copy()
            tokens[movable] = moved[rng.permutation(len(movable))]
            clauses.append(tokens)
        clone = dict(episode)
        clone["tokens"] = clauses
        out.append(clone)
    return out


def subject_position_histogram(episodes: list[dict]) -> dict[str, int]:
    counts: Counter = Counter()
    for episode in episodes:
        for index in episode["subject_indices"]:
            counts[str(int(index))] += 1
    return dict(sorted(counts.items(), key=lambda kv: int(kv[0])))


def contains_held(tokens: np.ndarray | list[np.ndarray]) -> bool:
    banned = set(held_token_ids())
    if isinstance(tokens, list):
        flat = np.concatenate([np.asarray(t).reshape(-1) for t in tokens])
    else:
        flat = np.asarray(tokens).reshape(-1)
    return any(int(tok) in banned for tok in flat)


def soft_mass(plane: np.ndarray, true_role: int, codes: np.ndarray, temp: float) -> tuple[float, int]:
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


def pad_batch(clauses: list[np.ndarray], pad: int = PAD) -> np.ndarray:
    width = max(len(c) for c in clauses)
    out = np.full((len(clauses), width), pad, dtype=np.int64)
    for i, clause in enumerate(clauses):
        out[i, : len(clause)] = clause
    return out
