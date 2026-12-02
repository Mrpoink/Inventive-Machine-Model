"""Light AST/rail audit for Stage 3a train/forward paths."""

from __future__ import annotations

import ast
import inspect

from imm_stage3a_realworld import model

BANNED = ("apply_law", "rebuild", "mode_bit", "gold_law", "law_id", "snap")
RAIL_FREE = (
    "train_imm",
    "train_unfactored",
    "train_causal",
    "forward_imm",
    "forward_unfactored",
    "forward_causal",
    "encode_tokens",
    "synthetic_oov_twoview",
)


def audit_sources() -> list[str]:
    failures: list[str] = []
    for name in RAIL_FREE:
        fn = getattr(model, name, None)
        if fn is None:
            failures.append(f"missing:{name}")
            continue
        source = inspect.getsource(fn)
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in BANNED:
                failures.append(f"{name}:{node.id}")
            if isinstance(node, ast.Attribute) and node.attr in BANNED:
                failures.append(f"{name}:{node.attr}")
    return failures
