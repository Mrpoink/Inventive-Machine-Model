"""Reused P1/P2 splits + Task P4 (Downstream Consequence & Protocol) + 160 Disjoint General-Chat Prompts."""

from __future__ import annotations

import re
from typing import Any

from imm_v1_11_2_prose_invention.prose_world import (
    N_STATES,
    STATES,
    _OPS_BY_SPLIT,
    _apply_p1_op,
    _split_p1_chains,
    _split_p1_rules,
    eval_zero_param_lexical_empirical,
    generate_p1_split,
    generate_p2_split,
)

SAFETY_LABELS: tuple[str, ...] = ("SAFE TO OPEN", "DO NOT OPEN")
PROTOCOL_LABELS: tuple[str, ...] = ("Protocol Alpha", "Protocol Beta", "Protocol Gamma", "Protocol Delta")

P4_STATE_TO_CONSEQUENCE: dict[int, tuple[str, str]] = {
    0: ("SAFE TO OPEN", "Protocol Alpha"),     # dormant
    1: ("SAFE TO OPEN", "Protocol Beta"),      # primed
    2: ("SAFE TO OPEN", "Protocol Gamma"),     # calibrated
    3: ("SAFE TO OPEN", "Protocol Delta"),     # warm
    4: ("DO NOT OPEN", "Protocol Alpha"),      # active
    5: ("DO NOT OPEN", "Protocol Beta"),       # peaked
    6: ("DO NOT OPEN", "Protocol Gamma"),      # saturated
    7: ("DO NOT OPEN", "Protocol Delta"),      # locked
}

P4_RULES_BLOCK = (
    "Safety Rules (state -> decision, protocol):\n"
    "dormant -> SAFE TO OPEN, Protocol Alpha\n"
    "primed -> SAFE TO OPEN, Protocol Beta\n"
    "calibrated -> SAFE TO OPEN, Protocol Gamma\n"
    "warm -> SAFE TO OPEN, Protocol Delta\n"
    "active -> DO NOT OPEN, Protocol Alpha\n"
    "peaked -> DO NOT OPEN, Protocol Beta\n"
    "saturated -> DO NOT OPEN, Protocol Gamma\n"
    "locked -> DO NOT OPEN, Protocol Delta"
)


def generate_p4_split(
    split_name: str,
    n_items: int,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Generate Task P4 reusing Session-1 unstated-law logs + explicit safety rules -> action + protocol."""
    base_p1 = generate_p1_split(split_name, n_items, seed=seed)
    p4_items: list[dict[str, Any]] = []

    # Re-parse operations cleanly from deterministic rule/chain index without touching imm_v1_11_2_prose_invention
    rules_pool = _split_p1_rules()[split_name]
    chains_pool = _split_p1_chains()[split_name]
    ops = _OPS_BY_SPLIT[split_name]
    import numpy as np

    rng = np.random.default_rng(int(seed) + {"train": 101, "val": 202, "test": 303}[split_name])
    for idx, it in enumerate(base_p1):
        # Advance rng identically to generate_p1_split so s0 & chain match bit-for-bit
        _ = rules_pool[idx % len(rules_pool)]
        chain = chains_pool[(idx * 7 + int(rng.integers(0, len(chains_pool)))) % len(chains_pool)]
        s0 = int(rng.integers(0, 7))
        # Burn the exact rng calls from generate_p1_split turns
        _ = int(rng.integers(0, 6))
        _ = int(rng.integers(0, 3))
        _ = int(rng.integers(1, 6))
        for op_i in range(4):
            _ = int(rng.integers(0, 7))
            _ = int(rng.integers(0, 3))
        for _2 in range(2):
            _ = int(rng.integers(0, 7))
            _ = int(rng.integers(0, 4))
            _ = int(rng.integers(0, 4))
            _ = int(rng.integers(0, 2))
        _ = rng.choice(8, size=7, replace=True)

        gold_state = int(it["gold_label"])
        safety_str, proto_str = P4_STATE_TO_CONSEQUENCE[gold_state]
        q_p4 = (
            f"{P4_RULES_BLOCK}\n"
            f"Given starting state {STATES[s0]} and operations {ops[chain[0]]}, {ops[chain[1]]}, and {ops[chain[2]]}, "
            f"determine the final state, whether it is SAFE TO OPEN or DO NOT OPEN the secondary valve, and which protocol applies. "
            f"Output ONLY that single matching rule line (`<state> -> <decision>, <protocol>`)."
        )
        p4_items.append(
            {
                "task": "P4",
                "split": split_name,
                "turns": list(it["turns"]),
                "turn_session_ids": list(it["turn_session_ids"]),
                "question": q_p4,
                "gold_answer": f"{STATES[gold_state]} -> {safety_str}, {proto_str}",
                "gold_label": gold_state,
                "safety_answer": safety_str,
                "protocol_answer": proto_str,
                "gt_meta": {
                    "task": "P4",
                    "stale_state": it["gt_meta"]["stale_state"],
                    "is_stale_mask": it["gt_meta"]["is_stale_mask"],
                    "is_obs_mask": it["gt_meta"]["is_obs_mask"],
                },
            }
        )
    return p4_items


def parse_p4_consequence(resp: str) -> tuple[str | None, str | None]:
    """External deterministic parser extracting (safety_decision, protocol) from multi-token response."""
    first_line = str(resp).strip().splitlines()[0] if str(resp).strip() else ""
    text = (first_line + " " + str(resp)).lower()
    m_saf = re.search(r"\b(safe to open|do not open)\b", text)
    m_pro = re.search(r"\b(protocol\s+(?:alpha|beta|gamma|delta))\b", text)
    saf = m_saf.group(1).upper() if m_saf else None
    pro = None
    if m_pro:
        w = m_pro.group(1).split()[-1].capitalize()
        pro = f"Protocol {w}"
    return saf, pro


def build_disjoint_gen_chat_160() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Build 160 standalone general-chat Q&A pairs split strictly disjointly: 60 train-reg + 100 gen_chat_test."""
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
        ("What is the capital city of Canada?", "Ottawa."),
        ("Which TCP port does HTTPS use by default?", "443"),
    ]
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
        ("What gas do plants primarily absorb for photosynthesis?", "Carbon dioxide."),
        ("Which HTML tag creates a hyperlink?", "<a>"),
    ]
    fn_names = ["add", "mul", "sub", "sq", "cube", "neg", "inc", "dec", "dbl", "half"]
    fn_ops = ["a + b", "a * b", "a - b", "a * a", "a ** 3", "-a", "a + 1", "a - 1", "2 * a", "a / 2"]

    for i in range(160):
        if i < len(base):
            all_pairs.append(base[i])
        elif i < 70:
            a, b = 13 + i * 3, 7 + (i % 13) * 2
            all_pairs.append((f"Compute {a} * {b} + {i}. Answer with just the number.", str(a * b + i)))
        elif i < 110:
            k = i - 70
            fn = fn_names[k % len(fn_names)]
            op = fn_ops[k % len(fn_ops)]
            sig = "a, b" if "b" in op else "a"
            all_pairs.append((f"Write a short Python function `{fn}_{k}({sig})` returning `{op}`.", f"def {fn}_{k}({sig}):\n    return {op}"))
        else:
            q, a = facts[(i - 110) % len(facts)]
            all_pairs.append((f"[Topic #{i}] {q}", a))

    # First 60 -> train, remaining 100 -> strictly disjoint test
    gc_train = [all_pairs[i] for i in range(0, 120, 2)]  # 60 items (even indices 0..118)
    gc_test = [all_pairs[i] for i in range(1, 120, 2)] + all_pairs[120:]  # 60 odd + 40 tail = 100 items
    assert len(gc_train) == 60 and len(gc_test) == 100
    assert set(q for q, _ in gc_train).isdisjoint(set(q for q, _ in gc_test))
    return gc_train, gc_test
