"""Source audit for the rail-free arms.

The predict and train paths of the staged arms must not name a law step, a
rebuild, a snap, or a mode bit. The hard rail and the law-softmax readout live
outside those functions. They may name a law. The arms may not.
"""

from __future__ import annotations

import ast
import inspect

from imm_encoder_bridge_stage1c import model

BANNED = ("apply_law", "rebuild", "mode_bit", "gold_law", "law_id", "snap")
RAIL_FREE = (
    "train_bridge_phase1",
    "train_bridge_phase2",
    "train_unfactored_phase1",
    "train_unfactored_phase2",
    "bridge_phase1_parts",
    "rollout_factored",
    "rollout_unfactored",
    "embed_factored",
    "embed_unfactored",
    "future_stable_factored",
    "unit_plane",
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
