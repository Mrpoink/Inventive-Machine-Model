"""Deterministic Stage 7a benchmark worlds: Dyck-JSON Multi-Bracket Closure & PyTrace Imperative Execution."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

WORLD_SEED = 2026

# ---------------------------------------------------------------------------
# Task 1: Dyck-JSON Multi-Bracket Closure
# ---------------------------------------------------------------------------
DYCK_VOCAB: tuple[str, ...] = (
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "{",
    "}",
    "[",
    "]",
    "(",
    ")",
    ":",
    ",",
    "k0",
    "k1",
    "k2",
    "k3",
    "k4",
    "k5",
    "k6",
    "k7",
    "fn0",
    "fn1",
    "fn2",
    "fn3",
    "str0",
    "str1",
    "str2",
    "str3",
    "int0",
    "int1",
    "int2",
    "int3",
    "int4",
    "int5",
    "int6",
    "int7",
    "true",
    "false",
)
DYCK_TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(DYCK_VOCAB)}
DYCK_PAD = DYCK_TOKEN_TO_ID["<PAD>"]
DYCK_BOS = DYCK_TOKEN_TO_ID["<BOS>"]
DYCK_EOS = DYCK_TOKEN_TO_ID["<EOS>"]
DYCK_VOCAB_SIZE = len(DYCK_VOCAB)

DYCK_KEYS = tuple(f"k{i}" for i in range(8))
DYCK_FN2 = ("fn0", "fn1")
DYCK_FN1 = ("fn2", "fn3")
DYCK_LEAVES = (
    "str0",
    "str1",
    "str2",
    "str3",
    "int0",
    "int1",
    "int2",
    "int3",
    "int4",
    "int5",
    "int6",
    "int7",
    "true",
    "false",
)
DYCK_CLOSERS = ("}", "]", ")")
DYCK_CLOSER_IDS = tuple(DYCK_TOKEN_TO_ID[c] for c in DYCK_CLOSERS)
DYCK_STRUCT_TOKENS = (":", ",", "(", "}", "]", ")", "<EOS>")
DYCK_STRUCT_IDS = tuple(DYCK_TOKEN_TO_ID[t] for t in DYCK_STRUCT_TOKENS)

DYCK_ID_MAX_LEN = 64
DYCK_OOD_MIN_LEN = 65
DYCK_OOD_MAX_LEN = 112


@dataclass
class _Node:
    kind: str  # "leaf", "obj", "arr", "fn2", "fn1"
    label: str  # leaf tok or fn name or ""
    keys: tuple[str, str] | None = None
    children: list[_Node] | None = None

    def max_depth(self) -> int:
        if self.kind == "leaf":
            return 0
        assert self.children is not None
        return 1 + max(c.max_depth() for c in self.children)

    def token_count(self) -> int:
        if self.kind == "leaf":
            return 1
        assert self.children is not None
        if self.kind == "obj":
            return 7 + self.children[0].token_count() + self.children[1].token_count()
        if self.kind == "arr":
            return 3 + self.children[0].token_count() + self.children[1].token_count()
        if self.kind == "fn2":
            return 4 + self.children[0].token_count() + self.children[1].token_count()
        if self.kind == "fn1":
            return 3 + self.children[0].token_count()
        raise ValueError(f"Unknown node kind: {self.kind}")

    def emit(self, out: list[str]) -> None:
        if self.kind == "leaf":
            out.append(self.label)
            return
        assert self.children is not None
        if self.kind == "obj":
            assert self.keys is not None
            out.extend(["{", self.keys[0], ":"])
            self.children[0].emit(out)
            out.extend([",", self.keys[1], ":"])
            self.children[1].emit(out)
            out.append("}")
        elif self.kind == "arr":
            out.append("[")
            self.children[0].emit(out)
            out.append(",")
            self.children[1].emit(out)
            out.append("]")
        elif self.kind == "fn2":
            out.extend([self.label, "("])
            self.children[0].emit(out)
            out.append(",")
            self.children[1].emit(out)
            out.append(")")
        elif self.kind == "fn1":
            out.extend([self.label, "("])
            self.children[0].emit(out)
            out.append(")")
        else:
            raise ValueError(f"Unknown node kind: {self.kind}")


def _make_leaf(rng: random.Random) -> _Node:
    return _Node(kind="leaf", label=rng.choice(DYCK_LEAVES))


def _make_container(rng: random.Random, allow_fn1: bool = True) -> _Node:
    kinds = ["obj", "arr", "fn2", "fn1"] if allow_fn1 else ["obj", "arr", "fn2"]
    kind = rng.choice(kinds)
    if kind == "obj":
        k1, k2 = rng.sample(DYCK_KEYS, 2)
        return _Node(kind="obj", label="{", keys=(k1, k2), children=[_make_leaf(rng), _make_leaf(rng)])
    if kind == "arr":
        return _Node(kind="arr", label="[", children=[_make_leaf(rng), _make_leaf(rng)])
    if kind == "fn2":
        return _Node(kind="fn2", label=rng.choice(DYCK_FN2), children=[_make_leaf(rng), _make_leaf(rng)])
    return _Node(kind="fn1", label=rng.choice(DYCK_FN1), children=[_make_leaf(rng)])


def _collect_expandable_leaves(node: _Node, depth_so_far: int, max_allowed_depth: int) -> list[tuple[_Node, int]]:
    if node.kind == "leaf":
        return []
    assert node.children is not None
    out: list[tuple[_Node, int]] = []
    cur_depth = depth_so_far + 1
    if cur_depth < max_allowed_depth:
        for idx, ch in enumerate(node.children):
            if ch.kind == "leaf":
                out.append((node, idx))
            else:
                out.extend(_collect_expandable_leaves(ch, cur_depth, max_allowed_depth))
    return out


def _build_dyck_tree(rng: random.Random, target_depth: int, min_len: int, max_len: int) -> _Node:
    for _attempt in range(500):
        # 1. Build a deterministic spine of exact depth `target_depth`
        # Bias toward 2-child containers when target_depth >= 5 so sibling slots exist to reach OOD lengths.
        allow_fn1_spine = target_depth <= 4
        root = _make_container(rng, allow_fn1=allow_fn1_spine or (rng.random() < 0.25))
        cur = root
        for lvl in range(1, target_depth):
            assert cur.children is not None
            child_idx = rng.randrange(len(cur.children))
            nxt = _make_container(rng, allow_fn1=allow_fn1_spine or (rng.random() < 0.30))
            cur.children[child_idx] = nxt
            cur = nxt

        # 2. Expand sibling leaf slots (preserving max_depth == target_depth) to hit length window.
        # Add 2 tokens for <BOS> and <EOS>.
        min_inner = min_len - 2
        max_inner = max_len - 2

        if target_depth >= 2:
            # Target a rich inner length inside [min_inner, max_inner]
            if target_depth <= 4:
                desired_min = min(max_inner, max(min_inner, 10 + 10 * (target_depth - 1)))
            else:
                desired_min = min_inner + rng.randint(4, max(4, (max_inner - min_inner) // 2))
            for _step in range(40):
                cur_len = root.token_count()
                if cur_len >= desired_min:
                    break
                slots = _collect_expandable_leaves(root, 0, target_depth)
                if not slots:
                    break
                parent, idx = rng.choice(slots)
                cand = _make_container(rng, allow_fn1=True)
                delta = cand.token_count() - 1
                if cur_len + delta <= max_inner:
                    assert parent.children is not None
                    parent.children[idx] = cand
                else:
                    # Try smaller container (fn1=4, arr=5)
                    small = _Node(kind="fn1", label=rng.choice(DYCK_FN1), children=[_make_leaf(rng)])
                    if cur_len + (small.token_count() - 1) <= max_inner:
                        assert parent.children is not None
                        parent.children[idx] = small
                    else:
                        break

        tot_len = root.token_count() + 2
        if min_len <= tot_len <= max_len and root.max_depth() == target_depth:
            return root
    raise RuntimeError(f"Failed to build Dyck tree depth={target_depth} in [{min_len}, {max_len}]")


def dyck_deterministic_parse(tokens: list[str]) -> dict[str, Any]:
    """Independent deterministic stack parser verifying 100% unique delimiter predictions."""
    if len(tokens) < 3 or tokens[0] != "<BOS>" or tokens[-1] != "<EOS>":
        raise AssertionError("Missing <BOS> or <EOS>")

    stack: list[list[Any]] = []
    # Frame: [kind, item_idx, arity, state, open_pos]
    # kind in {"{", "[", "("}
    expect_value = True
    pending_fn_paren = False
    max_depth = 0
    closer_positions: list[int] = []
    closer_depths: list[int] = []
    closer_spans: list[int] = []
    det_struct_positions: list[int] = []

    n = len(tokens)
    for pos in range(1, n):
        tok = tokens[pos]
        if pending_fn_paren:
            assert tok == "(", f"Expected '(' after fn at pos {pos}, got {tok}"
            det_struct_positions.append(pos)
            pending_fn_paren = False
            continue

        if pos == n - 1:
            assert tok == "<EOS>" and not stack and not expect_value
            det_struct_positions.append(pos)
            break

        if expect_value:
            if tok == "{":
                stack.append(["{", 0, 2, "need_key", pos])
                max_depth = max(max_depth, len(stack))
                expect_value = False
            elif tok == "[":
                stack.append(["[", 0, 2, "need_val", pos])
                max_depth = max(max_depth, len(stack))
                expect_value = True
            elif tok in DYCK_FN2:
                stack.append(["(", 0, 2, "need_val", pos])
                max_depth = max(max_depth, len(stack))
                pending_fn_paren = True
                expect_value = True
            elif tok in DYCK_FN1:
                stack.append(["(", 0, 1, "need_val", pos])
                max_depth = max(max_depth, len(stack))
                pending_fn_paren = True
                expect_value = True
            elif tok in DYCK_LEAVES:
                expect_value = False
                # Complete leaf value against top of stack
                if stack:
                    top = stack[-1]
                    top[1] += 1
                    top[3] = "need_comma" if top[1] < top[2] else "need_close"
            else:
                raise AssertionError(f"Unexpected token {tok} while expecting value at pos {pos}")
            continue

        # Not expecting value: must follow deterministic state of stack[-1]
        assert stack, f"Trailing token {tok} at pos {pos} after root completed"
        top = stack[-1]
        kind, item_idx, arity, state, open_pos = top
        if state == "need_key":
            assert kind == "{" and tok in DYCK_KEYS, f"Expected key at {pos}, got {tok}"
            top[3] = "need_colon"
        elif state == "need_colon":
            assert kind == "{" and tok == ":", f"Expected ':' at {pos}, got {tok}"
            det_struct_positions.append(pos)
            top[3] = "need_val"
            expect_value = True
        elif state == "need_comma":
            assert tok == ",", f"Expected ',' at {pos}, got {tok}"
            det_struct_positions.append(pos)
            top[3] = "need_key" if kind == "{" else "need_val"
            expect_value = kind != "{"
        elif state == "need_close":
            expected_closer = {"{": "}", "[": "]", "(": ")"}[kind]
            assert tok == expected_closer, f"Expected {expected_closer} at {pos}, got {tok}"
            det_struct_positions.append(pos)
            closer_positions.append(pos)
            closer_depths.append(len(stack))
            closer_spans.append(pos - open_pos)
            stack.pop()
            if stack:
                parent = stack[-1]
                parent[1] += 1
                parent[3] = "need_comma" if parent[1] < parent[2] else "need_close"
            expect_value = False
        else:
            raise AssertionError(f"Invalid parser state: {state}")

    # Find last non-closer token before the trailing closing brackets + <EOS>
    tail_start = n - 2
    while tail_start > 0 and tokens[tail_start] in DYCK_CLOSERS:
        tail_start -= 1
    # tail_start is index of last leaf; model at pos=tail_start predicts tokens[tail_start+1] (first closer)
    return {
        "max_depth": max_depth,
        "length": n,
        "closer_positions": closer_positions,
        "closer_depths": closer_depths,
        "closer_spans": closer_spans,
        "det_struct_positions": det_struct_positions,
        "tail_start": tail_start,
        "tail_len": (n - 1) - (tail_start + 1),  # number of closing brackets in trailing tail
    }


@dataclass
class DyckSplit:
    name: str
    tokens: torch.Tensor  # [N, L]
    lengths: torch.Tensor  # [N]
    depths: torch.Tensor  # [N] (sequence max depth 1..8)
    closer_mask: torch.Tensor  # [N, L-1] bool: target at t+1 is in { }, ], ) }
    struct_mask: torch.Tensor  # [N, L-1] bool: target at t+1 is deterministic struct delimiter
    tail_starts: torch.Tensor  # [N] index of last non-closer token
    tail_lens: torch.Tensor  # [N] number of trailing closing brackets before <EOS>
    max_bracket_span: int
    mean_bracket_span: float


def _build_dyck_split(
    name: str,
    depths_list: list[int],
    per_depth: int,
    rng: random.Random,
    seen_seqs: set[tuple[int, ...]],
) -> DyckSplit:
    seqs: list[list[int]] = []
    seq_depths: list[int] = []
    seq_tail_starts: list[int] = []
    seq_tail_lens: list[int] = []
    closer_pos_lists: list[list[int]] = []
    struct_pos_lists: list[list[int]] = []
    all_spans: list[int] = []

    for d in depths_list:
        min_len = 4 if d <= 4 else DYCK_OOD_MIN_LEN
        max_len = DYCK_ID_MAX_LEN if d <= 4 else DYCK_OOD_MAX_LEN
        count = 0
        tries = 0
        while count < per_depth:
            tries += 1
            if tries > per_depth * 40:
                raise RuntimeError(f"Too many collisions building Dyck split={name} depth={d}")
            tree = _build_dyck_tree(rng, target_depth=d, min_len=min_len, max_len=max_len)
            toks = ["<BOS>"]
            tree.emit(toks)
            toks.append("<EOS>")
            ids = tuple(DYCK_TOKEN_TO_ID[t] for t in toks)
            if ids in seen_seqs:
                continue
            parsed = dyck_deterministic_parse(toks)
            assert parsed["max_depth"] == d
            assert min_len <= parsed["length"] <= max_len
            seen_seqs.add(ids)
            seqs.append(list(ids))
            seq_depths.append(d)
            seq_tail_starts.append(int(parsed["tail_start"]))
            seq_tail_lens.append(int(parsed["tail_len"]))
            closer_pos_lists.append(parsed["closer_positions"])
            struct_pos_lists.append(parsed["det_struct_positions"])
            all_spans.extend(parsed["closer_spans"])
            count += 1

    # Shuffle within split deterministically
    order = list(range(len(seqs)))
    rng.shuffle(order)
    seqs = [seqs[i] for i in order]
    seq_depths = [seq_depths[i] for i in order]
    seq_tail_starts = [seq_tail_starts[i] for i in order]
    seq_tail_lens = [seq_tail_lens[i] for i in order]
    closer_pos_lists = [closer_pos_lists[i] for i in order]
    struct_pos_lists = [struct_pos_lists[i] for i in order]

    max_l = max(len(s) for s in seqs)
    n = len(seqs)
    tok_t = torch.full((n, max_l), DYCK_PAD, dtype=torch.long)
    len_t = torch.zeros(n, dtype=torch.long)
    closer_mask = torch.zeros((n, max_l - 1), dtype=torch.bool)
    struct_mask = torch.zeros((n, max_l - 1), dtype=torch.bool)

    for i, s in enumerate(seqs):
        l_i = len(s)
        tok_t[i, :l_i] = torch.tensor(s, dtype=torch.long)
        len_t[i] = l_i
        for p in closer_pos_lists[i]:
            closer_mask[i, p - 1] = True  # input pos p-1 predicts closer at p
        for p in struct_pos_lists[i]:
            struct_mask[i, p - 1] = True

    return DyckSplit(
        name=name,
        tokens=tok_t,
        lengths=len_t,
        depths=torch.tensor(seq_depths, dtype=torch.long),
        closer_mask=closer_mask,
        struct_mask=struct_mask,
        tail_starts=torch.tensor(seq_tail_starts, dtype=torch.long),
        tail_lens=torch.tensor(seq_tail_lens, dtype=torch.long),
        max_bracket_span=max(all_spans),
        mean_bracket_span=float(sum(all_spans) / max(len(all_spans), 1)),
    )


# ---------------------------------------------------------------------------
# Task 2: PyTrace Imperative Execution
# ---------------------------------------------------------------------------
PY_VOCAB: tuple[str, ...] = (
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "v0",
    "v1",
    "v2",
    "v3",
    "v4",
    "v5",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "=",
    "+=",
    "==",
    ":",
    ",",
    "(",
    ")",
    ";",
    "swap",
    "if",
    "else",
    "return",
    "#",
    "noop",
)
PY_TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(PY_VOCAB)}
PY_PAD = PY_TOKEN_TO_ID["<PAD>"]
PY_BOS = PY_TOKEN_TO_ID["<BOS>"]
PY_VOCAB_SIZE = len(PY_VOCAB)
PY_N_VARS = 6
PY_MOD = 8


def _sample_simple_op(rng: random.Random, state: list[int], force_non_noop: bool = False) -> tuple[list[str], str]:
    r = rng.random()
    if not force_non_noop and r < 0.25:
        return ["#", "noop"], "noop"
    if r < (0.60 if not force_non_noop else 0.45):
        i, j = rng.sample(range(PY_N_VARS), 2)
        return ["swap", "(", f"v{i}", ",", f"v{j}", ")"], "swap"
    if r < (0.80 if not force_non_noop else 0.72):
        i = rng.randrange(PY_N_VARS)
        c = rng.randint(1, PY_MOD - 1)
        return [f"v{i}", "+=", str(c)], "add"
    if r < (0.92 if not force_non_noop else 0.88):
        i, j = rng.sample(range(PY_N_VARS), 2)
        return [f"v{i}", "=", f"v{j}"], "copy"
    i = rng.randrange(PY_N_VARS)
    c = rng.randrange(PY_MOD)
    return [f"v{i}", "=", str(c)], "set"


def _exec_simple_op(op_toks: list[str], state: list[int]) -> None:
    if op_toks[0] == "#":
        return
    if op_toks[0] == "swap":
        i = int(op_toks[2][1:])
        j = int(op_toks[4][1:])
        state[i], state[j] = state[j], state[i]
        return
    if op_toks[1] == "+=":
        i = int(op_toks[0][1:])
        c = int(op_toks[2])
        state[i] = (state[i] + c) % PY_MOD
        return
    if op_toks[1] == "=":
        i = int(op_toks[0][1:])
        if op_toks[2].startswith("v"):
            j = int(op_toks[2][1:])
            state[i] = state[j]
        else:
            state[i] = int(op_toks[2])
        return
    raise ValueError(f"Unknown simple op: {op_toks}")


def pytrace_ref_eval(tokens: list[str]) -> int:
    """Independent reference interpreter for PyTrace token sequence."""
    assert tokens[0] == "<BOS>"
    assert tokens[-3] == "return" and tokens[-1] == "=="
    q_var = int(tokens[-2][1:])
    body = tokens[1:-3]
    stmts: list[list[str]] = []
    cur: list[str] = []
    for tok in body:
        if tok == ";":
            assert cur
            stmts.append(cur)
            cur = []
        else:
            cur.append(tok)
    assert not cur
    state = [0] * PY_N_VARS
    for st in stmts:
        if st[0] == "if":
            colon1 = st.index(":")
            else_idx = st.index("else")
            assert st[else_idx + 1] == ":"
            cond_var = int(st[1][1:])
            assert st[2] == "=="
            cond_val = int(st[3])
            op1 = st[colon1 + 1 : else_idx]
            op2 = st[else_idx + 2 :]
            if state[cond_var] == cond_val:
                _exec_simple_op(op1, state)
            else:
                _exec_simple_op(op2, state)
        else:
            _exec_simple_op(st, state)
    return int(state[q_var])


@dataclass
class PyTraceSplit:
    name: str
    tokens: torch.Tensor  # [N, L] (right-padded; query '==' is at lengths[i] - 1)
    lengths: torch.Tensor  # [N]
    targets: torch.Tensor  # [N] int64 in 0..7
    n_stmts: torch.Tensor  # [N]
    swap_counts: torch.Tensor  # [N]
    swap_heavy_mask: torch.Tensor  # [N] bool (swap_counts >= 2)
    noop_frac: float
    swap_frac: float


def _generate_pytrace_program(rng: random.Random, n_stmts: int) -> tuple[list[str], int, int, int, int]:
    toks: list[str] = ["<BOS>"]
    state = [rng.randrange(PY_MOD) for _ in range(PY_N_VARS)]
    for i in range(PY_N_VARS):
        toks.extend([f"v{i}", "=", str(state[i]), ";"])

    n_noop = 0
    n_swap = 0
    for _ in range(n_stmts):
        r = rng.random()
        if r < 0.25:
            op_toks = ["#", "noop"]
            toks.extend(op_toks + [";"])
            n_noop += 1
        elif r < 0.61:
            i, j = rng.sample(range(PY_N_VARS), 2)
            op_toks = ["swap", "(", f"v{i}", ",", f"v{j}", ")"]
            _exec_simple_op(op_toks, state)
            toks.extend(op_toks + [";"])
            n_swap += 1
        elif r < 0.76:
            i = rng.randrange(PY_N_VARS)
            c = rng.randint(1, PY_MOD - 1)
            op_toks = [f"v{i}", "+=", str(c)]
            _exec_simple_op(op_toks, state)
            toks.extend(op_toks + [";"])
        elif r < 0.85:
            i, j = rng.sample(range(PY_N_VARS), 2)
            op_toks = [f"v{i}", "=", f"v{j}"]
            _exec_simple_op(op_toks, state)
            toks.extend(op_toks + [";"])
        elif r < 0.90:
            i = rng.randrange(PY_N_VARS)
            c = rng.randrange(PY_MOD)
            op_toks = [f"v{i}", "=", str(c)]
            _exec_simple_op(op_toks, state)
            toks.extend(op_toks + [";"])
        else:
            vc = rng.randrange(PY_N_VARS)
            if rng.random() < 0.5:
                cond_val = state[vc]
            else:
                choices = [x for x in range(PY_MOD) if x != state[vc]]
                cond_val = rng.choice(choices)
            op1, k1 = _sample_simple_op(rng, state, force_non_noop=True)
            op2, k2 = _sample_simple_op(rng, state, force_non_noop=True)
            while op2 == op1:
                op2, k2 = _sample_simple_op(rng, state, force_non_noop=True)
            if state[vc] == cond_val:
                _exec_simple_op(op1, state)
                if k1 == "swap":
                    n_swap += 1
            else:
                _exec_simple_op(op2, state)
                if k2 == "swap":
                    n_swap += 1
            toks.extend(["if", f"v{vc}", "==", str(cond_val), ":"] + op1 + ["else", ":"] + op2 + [";"])

    q_var = rng.randrange(PY_N_VARS)
    toks.extend(["return", f"v{q_var}", "=="])
    target = int(state[q_var])
    ref = pytrace_ref_eval(toks)
    assert ref == target
    return toks, target, n_swap, n_noop, n_stmts


def _build_pytrace_split(
    name: str,
    n_samples: int,
    min_stmts: int,
    max_stmts: int,
    rng: random.Random,
    seen_progs: set[tuple[int, ...]],
) -> PyTraceSplit:
    seqs: list[list[int]] = []
    targets: list[int] = []
    n_stmts_list: list[int] = []
    swap_counts: list[int] = []
    tot_noops = 0
    tot_swaps = 0
    tot_stmts = 0

    while len(seqs) < n_samples:
        s_cnt = rng.randint(min_stmts, max_stmts)
        toks, tgt, n_sw, n_np, _ = _generate_pytrace_program(rng, s_cnt)
        ids = tuple(PY_TOKEN_TO_ID[t] for t in toks)
        if ids in seen_progs:
            continue
        seen_progs.add(ids)
        seqs.append(list(ids))
        targets.append(tgt)
        n_stmts_list.append(s_cnt)
        swap_counts.append(n_sw)
        tot_noops += n_np
        tot_swaps += n_sw
        tot_stmts += s_cnt

    max_l = max(len(s) for s in seqs)
    tok_t = torch.full((n_samples, max_l), PY_PAD, dtype=torch.long)
    len_t = torch.zeros(n_samples, dtype=torch.long)
    for i, s in enumerate(seqs):
        l_i = len(s)
        tok_t[i, :l_i] = torch.tensor(s, dtype=torch.long)
        len_t[i] = l_i

    sw_t = torch.tensor(swap_counts, dtype=torch.long)
    return PyTraceSplit(
        name=name,
        tokens=tok_t,
        lengths=len_t,
        targets=torch.tensor(targets, dtype=torch.long),
        n_stmts=torch.tensor(n_stmts_list, dtype=torch.long),
        swap_counts=sw_t,
        swap_heavy_mask=sw_t >= 2,
        noop_frac=float(tot_noops / max(tot_stmts, 1)),
        swap_frac=float(tot_swaps / max(tot_stmts, 1)),
    )


@dataclass
class Stage7aWorldsBundle:
    world_seed: int
    world_sha: str
    data_sha: str
    dyck_splits: dict[str, DyckSplit]
    pytrace_splits: dict[str, PyTraceSplit]


def world_sha256() -> str:
    return hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


def assert_world_sha(expected: str) -> str:
    actual = world_sha256()
    if actual != expected:
        raise RuntimeError(f"worlds.py SHA mismatch: actual={actual} != expected={expected}")
    return actual


def build_stage7a_worlds(world_seed: int = WORLD_SEED, expected_sha: str | None = None) -> Stage7aWorldsBundle:
    sha = assert_world_sha(expected_sha) if expected_sha is not None else world_sha256()
    rng_dyck = random.Random(int(world_seed) * 10007 + 11)
    rng_py = random.Random(int(world_seed) * 10007 + 29)

    seen_dyck: set[tuple[int, ...]] = set()
    dyck_splits = {
        "train": _build_dyck_split("train", [1, 2, 3, 4], per_depth=600, rng=rng_dyck, seen_seqs=seen_dyck),
        "val": _build_dyck_split("val", [1, 2, 3, 4], per_depth=75, rng=rng_dyck, seen_seqs=seen_dyck),
        "id_test": _build_dyck_split("id_test", [1, 2, 3, 4], per_depth=150, rng=rng_dyck, seen_seqs=seen_dyck),
        "ood_test": _build_dyck_split("ood_test", [5, 6, 7, 8], per_depth=150, rng=rng_dyck, seen_seqs=seen_dyck),
    }

    seen_py: set[tuple[int, ...]] = set()
    pytrace_splits = {
        "train": _build_pytrace_split("train", 3000, min_stmts=4, max_stmts=8, rng=rng_py, seen_progs=seen_py),
        "val": _build_pytrace_split("val", 400, min_stmts=4, max_stmts=8, rng=rng_py, seen_progs=seen_py),
        "id_test": _build_pytrace_split("id_test", 600, min_stmts=4, max_stmts=8, rng=rng_py, seen_progs=seen_py),
        "ood_test": _build_pytrace_split("ood_test", 600, min_stmts=9, max_stmts=14, rng=rng_py, seen_progs=seen_py),
    }

    h = hashlib.sha256()
    for k in ("train", "val", "id_test", "ood_test"):
        h.update(dyck_splits[k].tokens.numpy().tobytes())
        h.update(pytrace_splits[k].tokens.numpy().tobytes())
        h.update(pytrace_splits[k].targets.numpy().tobytes())

    return Stage7aWorldsBundle(
        world_seed=int(world_seed),
        world_sha=sha,
        data_sha=h.hexdigest(),
        dyck_splits=dyck_splits,
        pytrace_splits=pytrace_splits,
    )


def summarize_worlds(bundle: Stage7aWorldsBundle) -> dict[str, Any]:
    dyck_info = {}
    for k, sp in bundle.dyck_splits.items():
        dyck_info[k] = {
            "n": int(sp.tokens.shape[0]),
            "max_seq_len": int(sp.tokens.shape[1]),
            "min_len": int(sp.lengths.min().item()),
            "max_len": int(sp.lengths.max().item()),
            "n_closers": int(sp.closer_mask.sum().item()),
            "max_bracket_span": int(sp.max_bracket_span),
            "mean_bracket_span": float(sp.mean_bracket_span),
            "n_tail_ge2": int((sp.tail_lens >= 2).sum().item()),
        }
    py_info = {}
    for k, sp in bundle.pytrace_splits.items():
        py_info[k] = {
            "n": int(sp.tokens.shape[0]),
            "max_seq_len": int(sp.tokens.shape[1]),
            "min_len": int(sp.lengths.min().item()),
            "max_len": int(sp.lengths.max().item()),
            "n_swap_heavy": int(sp.swap_heavy_mask.sum().item()),
            "noop_frac": float(sp.noop_frac),
            "swap_frac": float(sp.swap_frac),
        }
    return {
        "world_seed": bundle.world_seed,
        "world_sha": bundle.world_sha,
        "data_sha": bundle.data_sha,
        "dyck_vocab_size": DYCK_VOCAB_SIZE,
        "py_vocab_size": PY_VOCAB_SIZE,
        "dyck": dyck_info,
        "pytrace": py_info,
    }
