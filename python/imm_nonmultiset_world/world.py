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
MIN_LEN = 12
MAX_LEN = 22
PREFIX_MIN = 1
PREFIX_MAX = 6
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
MOD = 83  # marks a pre-subject distractor noun; oracle skips MOD+noun
VOCAB = 84

LAWS = ("plus1", "plus3", "mirror", "stay")
TRAIN_TEMPLATES = (0, 1, 2, 3)
HELD_TEMPLATES = (4, 5)
DISTRACTOR_REGIMES = ("fixed_distractor", "random_distractor", "adversarial_distractor")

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


def draw_clause_length(rng: np.random.Generator) -> int:
    """Syntax-independent length. All syntaxes share this exact distribution."""
    return int(rng.integers(MIN_LEN, MAX_LEN + 1))


def draw_prefix_len(rng: np.random.Generator, length: int) -> int:
    """Syntax-independent prefix filler count before the clause core / subject."""
    # Leave room for subject + two markers + frame.
    max_prefix = min(PREFIX_MAX, int(length) - 4)
    low = min(PREFIX_MIN, max_prefix)
    high = max(low, max_prefix)
    return int(rng.integers(low, high + 1))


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
    """Place the two lexical markers. Relative order vs subject encodes syntax.

    Clean 4-way algebra:
      active   N a b
      passive  a N b
      fronted  b … N a
      relative N b a
    """
    mark_a, mark_b = lex_markers(family)
    before = [i for i in open_slots if i < subject]
    after = [i for i in open_slots if i > subject]
    if len(after) < 1 or (syntax in (SYNTAX_ACTIVE, SYNTAX_RELATIVE) and len(after) < 2):
        raise ValueError("not enough post-subject slots for markers")
    if syntax in (SYNTAX_PASSIVE, SYNTAX_FRONTED) and not before:
        raise ValueError("not enough pre-subject slots for markers")

    if syntax == SYNTAX_ACTIVE:
        ia, ib = after[0], after[1]
        tokens[ia] = mark_a
        tokens[ib] = mark_b
        return ia, ib
    if syntax == SYNTAX_PASSIVE:
        ia, ib = before[-1], after[0]
        tokens[ia] = mark_a
        tokens[ib] = mark_b
        return ia, ib
    if syntax == SYNTAX_FRONTED:
        ib, ia = before[-1], after[0]
        tokens[ib] = mark_b
        tokens[ia] = mark_a
        return ia, ib
    if syntax == SYNTAX_RELATIVE:
        ib, ia = after[0], after[1]
        tokens[ib] = mark_b
        tokens[ia] = mark_a
        return ia, ib
    raise ValueError(syntax)


def _subject_noun_indices(tokens: np.ndarray) -> list[int]:
    """Noun indices that are not a MOD-marked pre-subject distractor."""
    tokens = np.asarray(tokens, dtype=np.int64).reshape(-1)
    out = []
    for i, tok in enumerate(tokens):
        if NOUN0 <= int(tok) < NOUN0 + N_NOUNS:
            if i > 0 and int(tokens[i - 1]) == MOD:
                continue
            out.append(i)
    return out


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
    rng: np.random.Generator | None = None,
    length: int | None = None,
    prefix_len: int | None = None,
    pre_subject_distractor: bool | None = None,
) -> dict:
    """Build one clause.

    Length and prefix are drawn independent of syntax so subject_idx / clause_len
    cannot name the 4-way voice. The role lives only in the marker algebra
    around the subject: N a b / a N b / b … N a / N b a.
    """
    family, syntax = role_parts(role)
    if rng is None:
        rng = np.random.default_rng(0)
    if length is None:
        length = draw_clause_length(rng)
    length = int(length)
    if prefix_len is None:
        prefix_len = draw_prefix_len(rng, length)
    prefix_len = int(prefix_len)
    subject = prefix_len
    if subject < 1 or subject > length - 4:
        subject = max(1, min(length - 4, subject))
        prefix_len = subject

    tokens = np.full(length, PAD, dtype=np.int64)
    frame_pos = length - 1
    tokens[frame_pos] = FRAME0 + int(template)
    tokens[subject] = noun_id(noun)

    # MOD-marked pre-subject distractor. Must appear in the *training* stream
    # (not only adversarial eval) so a model can learn "skip the noun after MOD"
    # and transfer it to held nouns/templates. Leave the last pre-subject slot
    # free for passive/fronted markers (b … N a / a N b).
    if pre_subject_distractor is None:
        # ~1/2 of clauses with prefix>=3, across every regime including fixed train.
        pre_subject_distractor = bool(prefix_len >= 3 and int(rng.integers(0, 2)) == 1)
    used_pre = set()
    if pre_subject_distractor and prefix_len >= 3:
        mod_at = 0
        dist_at = 1
        tokens[mod_at] = MOD
        tokens[dist_at] = noun_id(distractor)
        used_pre = {mod_at, dist_at}

    open_slots = [
        i
        for i in range(length)
        if i not in (subject, frame_pos) and i not in used_pre
    ]
    mark_a_pos, mark_b_pos = _place_markers(tokens, subject, family, syntax, open_slots)
    used = {subject, frame_pos, mark_a_pos, mark_b_pos} | used_pre
    free = [i for i in open_slots if i not in used]
    _fill_function_words(tokens, template, free)

    if free:
        tokens[free[0]] = ADJ0 + int(adj_a)
    if len(free) > 1:
        tokens[free[1]] = ADJ0 + int(adj_b)
    # Default distractor sits after the subject unless already placed pre-subject.
    if not used_pre:
        after_free = [i for i in free[2:] if i > subject]
        if after_free:
            tokens[after_free[0]] = noun_id(distractor)

    return {
        "tokens": tokens,
        "length": int(length),
        "subject_index": int(subject),
        "prefix_len": int(prefix_len),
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
        "pre_subject_distractor": bool(used_pre),
    }


def render_clause(
    noun: int,
    role: int,
    template: int,
    adj_a: int,
    adj_b: int,
    distractor: int,
    regime: str = "fixed_distractor",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    return render(noun, role, template, adj_a, adj_b, distractor, regime, rng=rng)["tokens"]


def oracle_role(tokens: np.ndarray) -> int:
    """Exact rule on raw tokens only: family from markers, syntax from order.

    Subject is the leftmost noun that is not immediately preceded by MOD, so a
    pre-subject adversarial distractor cannot steal the parse via leftmost-noun.
    """
    tokens = np.asarray(tokens, dtype=np.int64).reshape(-1)
    noun_positions = _subject_noun_indices(tokens)
    if not noun_positions:
        raise ValueError("no subject noun")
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
    rng: np.random.Generator | None = None,
) -> tuple[dict, dict]:
    """Same lexical cues, inverted syntax/voice. Multiset of cue tokens identical.

    Length and prefix are shared so only marker order / voice changes.
    """
    family, syntax = role_parts(role)
    other = compose_role(family, invert_syntax(syntax))
    if rng is None:
        rng = np.random.default_rng([int(noun), int(role), int(template), 17])
    length = draw_clause_length(rng)
    prefix = draw_prefix_len(rng, length)
    left = render(
        noun,
        role,
        template,
        adj_a,
        adj_b,
        distractor,
        "fixed_distractor",
        length=length,
        prefix_len=prefix,
        pre_subject_distractor=False,
    )
    right = render(
        noun,
        other,
        template,
        adj_a,
        adj_b,
        distractor,
        "fixed_distractor",
        length=length,
        prefix_len=prefix,
        pre_subject_distractor=False,
    )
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
        clause = render(
            noun,
            int(roles[step]),
            template,
            adj_a,
            adj_b,
            distractor,
            regime,
            rng=rng,
        )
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
                    clause = render(
                        noun,
                        slot,
                        template,
                        adj_a,
                        adj_b,
                        distractor,
                        regime,
                        rng=rng,
                    )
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
