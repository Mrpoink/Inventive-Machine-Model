"""Source audit for the rail-free arms.

The predict and train paths must not name a law step, a rebuild, a snap, or a
mode bit. The hard rail and the law-softmax readout live outside those
functions. They may name a law. The arms may not.
"""

from __future__ import annotations

import ast
import inspect

from imm_stage2e_stable_fairness import model

BANNED = ("apply_law", "rebuild", "mode_bit", "gold_law", "law_id", "snap")
RAIL_FREE = (
    "train_factored",
    "train_factored_cached",
    "train_unfactored",
    "_factored_loss",
    "factored_parts",
    "_synthetic_oov_parts",
    "_synthetic_oov_twoview_parts",
    "rollout_factored",
    "rollout_unfactored",
    "embed_factored",
    "embed_unfactored",
    "future_stable_factored",
)


def audit_sources() -> list[str]:
    failures = []
    for name in RAIL_FREE:
        source = inspect.getsource(getattr(model, name))
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in BANNED:
                failures.append(f"{name}:{node.id}")
            if isinstance(node, ast.Attribute) and node.attr in BANNED:
                failures.append(f"{name}:{node.attr}")
    return failures
