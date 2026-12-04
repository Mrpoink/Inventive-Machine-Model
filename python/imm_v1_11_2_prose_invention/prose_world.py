"""Synthetic real-text prose worlds for Task P1, Task P2, Disjoint Gen-Chat, and 0p-Lexical-Empirical."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np

STATES: tuple[str, ...] = (
    "dormant",
    "primed",
    "calibrated",
    "warm",
    "active",
    "peaked",
    "saturated",
    "locked",
)
STATE_TO_ID: dict[str, int] = {s: i for i, s in enumerate(STATES)}
N_STATES = len(STATES)

# Disjoint action phrasings across splits (semantic grounding via Qwen3, zero verbatim template leak)
_OPS_BY_SPLIT: dict[str, tuple[str, str, str, str]] = {
    "train": ("venting the manifold", "pulsing the coil", "cycling the valve", "flushing the chamber"),
    "val": ("opening the manifold vent", "sending a coil pulse", "toggling the main valve", "rinsing the chamber"),
    "test": ("bleeding the intake line", "firing an inductive burst", "switching the bypass gate", "purging the vessel"),
}

# Strictly disjoint chitchat distractors per split
_CHITCHAT_BY_SPLIT: dict[str, tuple[str, ...]] = {
    "train": (
        "Hey, did you see the new espresso pods in the breakroom?",
        "I have to renew my lab badge before next Tuesday.",
        "The hallway AC feels way colder than yesterday.",
        "Someone left a blue umbrella by the elevator door.",
        "My commute took forty minutes because of roadwork on Oak Street.",
        "Let's remember to order more thermal printer labels on Friday.",
        "Did the courier drop off the calibration stickers yet?",
        "I'm grabbing a sandwich from the deli across the plaza.",
    ),
    "val": (
        "Have you tried the sourdough bagels from the corner bakery?",
        "They are repainting the third-floor conference room this afternoon.",
        "I forgot my laptop charger in the seminar hall again.",
        "Traffic near the bridge was backed up for twenty minutes.",
        "Remember to submit your travel receipts before five o'clock.",
        "The vending machine on floor two is out of sparkling water.",
        "It started drizzling right when I stepped off the train.",
        "We should schedule the inventory count for Thursday morning.",
    ),
    "test": (
        "Did anyone water the fern on the reception desk this morning?",
        "I'm thinking of biking along the river trail this weekend.",
        "The mailroom moved our parcel lockers near the loading bay.",
        "My dentist appointment got pushed back to next Wednesday.",
        "Look at how bright the sunset is from the west window.",
        "We ran out of whiteboard markers in bay four again.",
        "I accidentally brewed decaf for the afternoon meeting.",
        "The parking garage gate was stuck open for ten minutes.",
    ),
}

# Strictly disjoint P1 1-step & 2-step anecdotal observation templates per split (never naming rule types!)
_P1_OBS1_TPL: dict[str, tuple[str, ...]] = {
    "train": (
        "Earlier the unit sat at {s0}; right after {op1}, it settled into {s1}.",
        "Starting from {s0}, {op1} left the rig in the {s1} reading.",
        "When we checked it at {s0} and tried {op1}, the gauge moved to {s1}.",
    ),
    "val": (
        "With the bench beginning at {s0}, {op1} brought the readout to {s1}.",
        "A quick run from {s0} using {op1} put the apparatus at {s1}.",
        "From an initial {s0} baseline, {op1} shifted the status to {s1}.",
    ),
    "test": (
        "An afternoon log noted {s0} beforehand, and following {op1} it landed on {s1}.",
        "Observed at {s0} initially, applying {op1} caused the indicator to become {s1}.",
        "Records show the chassis went from {s0} to {s1} immediately upon {op1}.",
    ),
}

_P1_OBS2_TPL: dict[str, tuple[str, ...]] = {
    "train": (
        "In a two-part check from {s0}, doing {op1} and then {op2} ended at {s2}.",
        "We also tested {s0} with {op1} followed by {op2}, finishing at {s2}.",
    ),
    "val": (
        "Running {op1} then {op2} from {s0} produced a final {s2} state.",
        "A back-to-back sequence of {op1} and {op2} starting at {s0} yielded {s2}.",
    ),
    "test": (
        "Under a paired sequence from {s0}, first {op1} and next {op2} resulted in {s2}.",
        "Chaining {op1} before {op2} out of {s0} drove the telemetry to {s2}.",
    ),
}

_P1_STALE_TPL: dict[str, tuple[str, ...]] = {
    "train": (
        "Before we replaced the old board, starting at {s0} with {op1} used to give {s_bad}; ignore that old board now.",
    ),
    "val": (
        "Prior to yesterday's rewiring, {s0} plus {op1} gave {s_bad}, though that legacy behavior no longer holds.",
    ),
    "test": (
        "On the retired sensor firmware, {s0} under {op1} read {s_bad}, before the hardware swap superseded it.",
    ),
}

_P1_QUERY_TPL: dict[str, str] = {
    "train": "Given the system is currently {s0}, if we apply {op1}, then {op2}, and finally {op3}, what single qualitative state will it reach? Answer with only the state word.",
    "val": "Suppose the apparatus starts at {s0} and undergoes {op1}, followed by {op2}, and then {op3}. Reply with only the final state word.",
    "test": "Assuming a starting state of {s0}, after sequentially executing {op1}, {op2}, and {op3}, state only the single resulting qualitative state word.",
}

# Disjoint P2 object codenames and templates across splits
_P2_NAMES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "train": (("Sample A-1", "Sample A-2", "Sample A-3"), ("Reagent B-1", "Reagent B-2", "Reagent B-3")),
    "val": (("Compound V-1", "Compound V-2"), ("Additive W-1", "Additive W-2")),
    "test": (("Specimen Z-1", "Specimen Z-2", "Specimen Z-3"), ("Catalyst Q-1", "Catalyst Q-2", "Catalyst Q-3")),
}

_P2_OBS_TPL: dict[str, tuple[str, ...]] = {
    "train": (
        "Testing {obj} by itself from {s0} with {op} produced {s1}.",
        "Solo bench log for {obj}: started {s0}, applied {op}, ended {s1}.",
    ),
    "val": (
        "Isolated check on {obj} beginning at {s0} under {op} reached {s1}.",
        "Alone in the chamber, {obj} moved from {s0} to {s1} via {op}.",
    ),
    "test": (
        "Single-component trial of {obj}: initial {s0}, after {op} it stabilized at {s1}.",
        "When {obj} was evaluated independently at {s0}, {op} drove it to {s1}.",
    ),
}

_P2_QUERY_TPL: dict[str, str] = {
    "train": "We now combine {a_name} and {b_name} together for the first time at {s0} and run {op}. Answer with only the single resulting state word.",
    "val": "Mixing {a_name} with {b_name} for the very first time starting from {s0} under {op} yields what single state word?",
    "test": "Upon first-contact pairing of {a_name} and {b_name} initialized at {s0}, executing {op} leads to which single qualitative state word?",
}


def _apply_p1_op(state: int, op_idx: int, rule: tuple[int, int, int, int]) -> int:
    """Apply latent rule (d0, flip_mask, d2, clamp_thresh) over 8 states.

    - op 0: Abelian shift (s + d0) % 8
    - op 1: Order-sensitive dihedral XOR (s ^ flip_mask) % 8
    - op 2: Order-sensitive affine odd-mult (3 * s + d2) % 8
    - op 3: Irreversible clamp/reset: if s >= clamp_thresh -> locked (7); else -> dormant (0)
    Once locked (7), all subsequent ops remain locked (7).
    """
    if state == 7:
        return 7
    d0, flip_mask, d2, clamp_thresh = rule
    if op_idx == 0:
        nxt = (state + d0) % 7  # stays in 0..6 unless clamped
        return int(nxt)
    if op_idx == 1:
        nxt = ((state % 7) ^ flip_mask) % 7
        return int(nxt)
    if op_idx == 2:
        nxt = (3 * (state % 7) + d2) % 7
        return int(nxt)
    # op 3: irreversible clamp vs reset
    if state >= clamp_thresh:
        return 7
    return 0


def _split_p1_rules() -> dict[str, list[tuple[int, int, int, int]]]:
    all_rules = [
        (d0, fm, d2, ct)
        for d0 in (1, 2, 3)
        for fm in (1, 2, 3, 4)
        for d2 in (1, 2, 4)
        for ct in (4, 5)
    ]
    # Deterministic partition of rule tuples into train / val / test (zero overlap!)
    rng = np.random.default_rng(111201)
    idx = rng.permutation(len(all_rules)).tolist()
    n_tr = int(0.60 * len(all_rules))
    n_va = int(0.15 * len(all_rules))
    return {
        "train": [all_rules[i] for i in idx[:n_tr]],
        "val": [all_rules[i] for i in idx[n_tr : n_tr + n_va]],
        "test": [all_rules[i] for i in idx[n_tr + n_va :]],
    }


def _split_p1_chains() -> dict[str, list[tuple[int, int, int]]]:
    all_chains = [(a, b, c) for a in range(4) for b in range(4) for c in range(4)]
    rng = np.random.default_rng(111202)
    idx = rng.permutation(len(all_chains)).tolist()
    return {
        "train": [all_chains[i] for i in idx[:36]],
        "val": [all_chains[i] for i in idx[36:46]],
        "test": [all_chains[i] for i in idx[46:]],
    }


def generate_p1_split(
    split_name: str,
    n_items: int,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Generate Task P1 (Unstated Prose Law Induction in Chitchat) with strict template/rule/chain disjointness."""
    rules_pool = _split_p1_rules()[split_name]
    chains_pool = _split_p1_chains()[split_name]
    ops = _OPS_BY_SPLIT[split_name]
    chats = _CHITCHAT_BY_SPLIT[split_name]
    tpl1 = _P1_OBS1_TPL[split_name]
    tpl2 = _P1_OBS2_TPL[split_name]
    tpl_stale = _P1_STALE_TPL[split_name]
    q_tpl = _P1_QUERY_TPL[split_name]

    rng = np.random.default_rng(int(seed) + {"train": 101, "val": 202, "test": 303}[split_name])
    items: list[dict[str, Any]] = []

    for idx in range(int(n_items)):
        rule = rules_pool[idx % len(rules_pool)]
        chain = chains_pool[(idx * 7 + int(rng.integers(0, len(chains_pool)))) % len(chains_pool)]
        s0 = int(rng.integers(0, 7))

        # Construct Session 1: 6-7 observations (including 1 superseded stale anecdote) + 6-7 chitchat turns
        obs_turns: list[tuple[str, bool, bool]] = []  # (text, is_obs, is_stale)
        # 1. One earlier stale observation followed later by hardware-swap update
        s_st = int(rng.integers(0, 6))
        op_st = int(rng.integers(0, 3))
        s_true_st = _apply_p1_op(s_st, op_st, rule)
        s_bad = (s_true_st + int(rng.integers(1, 6))) % 7
        obs_turns.append((tpl_stale[0].format(s0=STATES[s_st], op1=ops[op_st], s_bad=STATES[s_bad]), True, True))

        # 2. Four 1-step observations covering all 4 ops cleanly (after swap)
        for op_i in range(4):
            si = int(rng.integers(0, 7))
            if op_i == 3:
                # Ensure clamp threshold is identifiable by testing high or low state
                si = int(rule[3]) if (idx % 2 == 0) else max(0, int(rule[3]) - 1)
            so = _apply_p1_op(si, op_i, rule)
            txt = tpl1[int(rng.integers(0, len(tpl1)))].format(s0=STATES[si], op1=ops[op_i], s1=STATES[so])
            if op_i == op_st:
                txt = "After the new controller board was installed: " + txt
            obs_turns.append((txt, True, False))

        # 3. Two 2-step order-sensitive observations (never 3-step!)
        for _ in range(2):
            si = int(rng.integers(0, 7))
            oa, ob = int(rng.integers(0, 4)), int(rng.integers(0, 4))
            sm = _apply_p1_op(si, oa, rule)
            sf = _apply_p1_op(sm, ob, rule)
            txt = tpl2[int(rng.integers(0, len(tpl2)))].format(
                s0=STATES[si], op1=ops[oa], op2=ops[ob], s2=STATES[sf]
            )
            obs_turns.append((txt, True, False))

        # Interleave 7 casual chitchat turns (total = 14 turns)
        chat_picks = rng.choice(len(chats), size=7, replace=True)
        chat_turns = [(chats[int(ci)], False, False) for ci in chat_picks]

        # Keep stale turn strictly before the updated op_st turn
        n_total = len(obs_turns) + len(chat_turns)
        turns_text: list[str] = []
        turn_sids: list[int] = []
        is_obs_flags: list[bool] = []
        is_stale_flags: list[bool] = []
        # Deterministic interleave: chat, obs, chat, obs, ...
        oi, ci = 0, 0
        for t in range(n_total):
            if (t % 2 == 0 and ci < len(chat_turns)) or oi >= len(obs_turns):
                txt, io, ist = chat_turns[ci]
                ci += 1
            else:
                txt, io, ist = obs_turns[oi]
                oi += 1
            turns_text.append(f"user: {txt}")
            turn_sids.append(0)  # Session 1
            is_obs_flags.append(io)
            is_stale_flags.append(ist)

        # Target 3-step composition in Session 2
        cur_s = s0
        for op_k in chain:
            cur_s = _apply_p1_op(cur_s, op_k, rule)
        gold_word = STATES[cur_s]
        q_text = q_tpl.format(
            s0=STATES[s0],
            op1=ops[chain[0]],
            op2=ops[chain[1]],
            op3=ops[chain[2]],
        )
        items.append(
            {
                "task": "P1",
                "split": split_name,
                "turns": turns_text,
                "turn_session_ids": turn_sids,
                "question": q_text,
                "gold_answer": gold_word,
                "gold_label": int(cur_s),
                "gt_meta": {
                    "task": "P1",
                    "stale_state": STATES[s_bad],
                    "is_stale_mask": is_stale_flags,
                    "is_obs_mask": is_obs_flags,
                },
            }
        )
    return items


def _p2_solo_step(s: int, op: int, traits: tuple[int, int]) -> int:
    """Single-object step revealing (alpha in 0..3, beta in 0..1)."""
    alpha, beta = traits
    if op == 0:
        return int((s + alpha + 1) % 7)
    if op == 1:
        return int(((s % 7) ^ (1 if beta == 0 else 3)) % 7)
    return int((2 * (s % 7) + alpha + beta) % 7)


def _p2_ab_step(s: int, op: int, traits_a: tuple[int, int], traits_b: tuple[int, int]) -> int:
    """First-contact A+B bilinear/XOR interaction step."""
    alpha_ab = (traits_a[0] + traits_b[0] + 1) % 4
    beta_ab = traits_a[1] ^ traits_b[1]
    if op == 0:
        return int((s + alpha_ab + 2 * beta_ab + 1) % 8)
    if op == 1:
        return int(((s + alpha_ab) ^ (5 if beta_ab == 1 else 2)) % 8)
    return int((3 * s + alpha_ab + 3 * beta_ab) % 8)


def _split_p2_trait_pairs() -> dict[str, list[tuple[tuple[int, int], tuple[int, int]]]]:
    all_traits = [(a, b) for a in range(4) for b in range(2)]  # 8 trait profiles
    all_pairs = [(ta, tb) for ta in all_traits for tb in all_traits]  # 64 (A, B) pairs
    rng = np.random.default_rng(111203)
    idx = rng.permutation(len(all_pairs)).tolist()
    return {
        "train": [all_pairs[i] for i in idx[:40]],
        "val": [all_pairs[i] for i in idx[40:48]],
        "test": [all_pairs[i] for i in idx[48:]],
    }


def generate_p2_split(
    split_name: str,
    n_items: int,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Generate Task P2 (First-Contact A+B Prose Interaction) with zero A+B examples in Episodes 1-2."""
    pair_pool = _split_p2_trait_pairs()[split_name]
    ops = _OPS_BY_SPLIT[split_name]
    chats = _CHITCHAT_BY_SPLIT[split_name]
    a_names, b_names = _P2_NAMES[split_name]
    tpl_obs = _P2_OBS_TPL[split_name]
    q_tpl = _P2_QUERY_TPL[split_name]

    rng = np.random.default_rng(int(seed) + {"train": 401, "val": 502, "test": 603}[split_name])
    items: list[dict[str, Any]] = []

    for idx in range(int(n_items)):
        ta, tb = pair_pool[idx % len(pair_pool)]
        a_name = a_names[idx % len(a_names)]
        b_name = b_names[(idx // len(a_names)) % len(b_names)]

        turns_text: list[str] = []
        turn_sids: list[int] = []
        is_obs_flags: list[bool] = []

        # Episode 1: A alone (3 obs + 2 chitchat = 5 turns)
        ep1_obs = []
        for op_i in range(3):
            si = int(rng.integers(0, 7))
            so = _p2_solo_step(si, op_i, ta)
            txt = tpl_obs[int(rng.integers(0, len(tpl_obs)))].format(
                obj=a_name, s0=STATES[si], op=ops[op_i], s1=STATES[so]
            )
            ep1_obs.append(txt)
        for t in range(5):
            if t in (1, 3):
                turns_text.append(f"user: {chats[int(rng.integers(0, len(chats)))]}")
                is_obs_flags.append(False)
            else:
                turns_text.append(f"user: {ep1_obs.pop(0)}")
                is_obs_flags.append(True)
            turn_sids.append(0)

        # Episode 2: B alone (3 obs + 2 chitchat = 5 turns)
        ep2_obs = []
        for op_i in range(3):
            si = int(rng.integers(0, 7))
            so = _p2_solo_step(si, op_i, tb)
            txt = tpl_obs[int(rng.integers(0, len(tpl_obs)))].format(
                obj=b_name, s0=STATES[si], op=ops[op_i], s1=STATES[so]
            )
            ep2_obs.append(txt)
        for t in range(5):
            if t in (0, 2):
                turns_text.append(f"user: {chats[int(rng.integers(0, len(chats)))]}")
                is_obs_flags.append(False)
            else:
                turns_text.append(f"user: {ep2_obs.pop(0)}")
                is_obs_flags.append(True)
            turn_sids.append(1)

        # Episode 3: First-contact A+B query (zero A+B examples in context!)
        s0 = int(rng.integers(0, 8))
        op_q = int(rng.integers(0, 3))
        gold_s = _p2_ab_step(s0, op_q, ta, tb)
        q_text = q_tpl.format(a_name=a_name, b_name=b_name, s0=STATES[s0], op=ops[op_q])

        items.append(
            {
                "task": "P2",
                "split": split_name,
                "turns": turns_text,
                "turn_session_ids": turn_sids,
                "question": q_text,
                "gold_answer": STATES[gold_s],
                "gold_label": int(gold_s),
                "gt_meta": {
                    "task": "P2",
                    "stale_state": None,
                    "is_stale_mask": [False] * len(turns_text),
                    "is_obs_mask": is_obs_flags,
                },
            }
        )
    return items


def build_disjoint_gen_chat() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Build 100 standalone Q&A pairs split strictly disjointly into 50 train-reg and 50 eval-test."""
    all_pairs: list[tuple[str, str]] = []
    base = [
        ("Write a Python one-liner to reverse a string s.", "s[::-1]"),
        ("What is the time complexity of binary search on a sorted array?", "O(log n)"),
        ("In Python, which keyword defines an anonymous function?", "lambda"),
        ("What HTTP status code means Not Found?", "404"),
        ("What is the chemical symbol for gold?", "Au"),
        ("Convert binary 10110 to decimal.", "22"),
        ("Which data structure follows LIFO order?", "A stack."),
        ("What is the derivative of sin(x) with respect to x?", "cos(x)"),
        ("Write a SQL clause to filter grouped rows.", "HAVING"),
        ("What does GIL stand for in CPython?", "Global Interpreter Lock"),
    ]
    for i in range(100):
        if i < len(base):
            all_pairs.append(base[i])
        elif i < 40:
            a, b = 13 + i * 3, 7 + (i % 11) * 2
            all_pairs.append((f"Compute {a} * {b} + {i}. Answer with just the number.", str(a * b + i)))
        elif i < 70:
            k = i - 40
            fn_names = ["add", "mul", "sub", "sq", "cube", "neg", "inc", "dec", "dbl", "half"]
            ops = ["a + b", "a * b", "a - b", "a * a", "a ** 3", "-a", "a + 1", "a - 1", "2 * a", "a / 2"]
            fn = fn_names[k % len(fn_names)]
            op = ops[k % len(ops)]
            sig = "a, b" if "b" in op else "a"
            all_pairs.append((f"Write a short Python function `{fn}_{k}({sig})` returning `{op}`.", f"def {fn}_{k}({sig}):\n    return {op}"))
        else:
            facts = [
                ("What planet is closest to the Sun?", "Mercury."),
                ("What is the freezing point of water in Celsius?", "0 degrees Celsius."),
                ("Which protocol secures HTTP with TLS?", "HTTPS."),
                ("In Git, which command creates a new branch and switches to it?", "git checkout -b <branch>"),
                ("What is the square root of 144?", "12."),
                ("What does JSON stand for?", "JavaScript Object Notation."),
                ("In PyTorch, which function disables gradient tracking?", "torch.no_grad()"),
                ("What is the capital of Japan?", "Tokyo."),
                ("Which sorting algorithm has O(n log n) worst-case complexity?", "Merge sort."),
                ("What is 2 to the power of 10?", "1024."),
            ]
            q, a = facts[(i - 70) % len(facts)]
            all_pairs.append((f"[{i}] {q}", a))

    gc_train = [all_pairs[i] for i in range(0, 100, 2)]
    gc_test = [all_pairs[i] for i in range(1, 100, 2)]
    assert set(q for q, _ in gc_train).isdisjoint(set(q for q, _ in gc_test))
    return gc_train, gc_test


def _extract_ngrams(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    feats = set(toks)
    for i in range(len(toks) - 1):
        feats.add(toks[i] + "_" + toks[i + 1])
    return feats


def eval_zero_param_lexical_empirical(
    train_items: list[dict[str, Any]],
    test_items: list[dict[str, Any]],
) -> float:
    """0-param surface word/bigram empirical log-likelihood classifier (anti-lexical-shortcut audit)."""
    class_counts = np.ones((N_STATES,), dtype=np.float64)
    tok_counts: dict[str, np.ndarray] = defaultdict(lambda: np.ones((N_STATES,), dtype=np.float64))
    vocab_size = 0

    for it in train_items:
        y = int(it["gold_label"])
        class_counts[y] += 1.0
        txt = " ".join(it["turns"][-4:]) + " " + str(it["question"])
        for ng in _extract_ngrams(txt):
            if ng not in tok_counts:
                vocab_size += 1
            tok_counts[ng][y] += 1.0

    log_prior = np.log(class_counts / class_counts.sum())
    denom = class_counts + max(float(vocab_size), 1.0) * 0.05

    hits = []
    for it in test_items:
        scores = log_prior.copy()
        txt = " ".join(it["turns"][-4:]) + " " + str(it["question"])
        for ng in _extract_ngrams(txt):
            if ng in tok_counts:
                scores += np.log(tok_counts[ng] / denom)
        pred = int(np.argmax(scores))
        hits.append(1.0 if pred == int(it["gold_label"]) else 0.0)
    return float(np.mean(hits)) if hits else 0.0
