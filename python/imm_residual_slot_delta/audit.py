"""Refuse a law index or a code replacement inside inference."""

from __future__ import annotations

import ast
import inspect
import textwrap

from imm_residual_slot_delta.lattice import cabinet_residual
from imm_residual_slot_delta.model import FullReemit, SlotDelta, predict_full, predict_slot

BANNED = (
    "rebuild",
    "decode",
    "apply_law",
    "snap",
    "one_hot",
    "pack",
    "mode_bit",
    "successor",
    "frozen_code",
    "write_map",
)


def source_audit() -> list[str]:
    fails: list[str] = []
    texts = {
        "slot_forward": inspect.getsource(SlotDelta.forward),
        "slot_backward": inspect.getsource(SlotDelta.backward),
        "full_forward": inspect.getsource(FullReemit.forward),
        "full_backward": inspect.getsource(FullReemit.backward),
        "predict_slot": inspect.getsource(predict_slot),
        "predict_full": inspect.getsource(predict_full),
        "cabinet_residual": inspect.getsource(cabinet_residual),
    }
    for name, src in texts.items():
        if any(word in src for word in BANNED):
            for word in BANNED:
                if word in src:
                    fails.append(f"{name}_text_{word}")
        tree = ast.parse(textwrap.dedent(src))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in BANNED:
                fails.append(f"{name}_names_{node.id}")
            if isinstance(node, ast.Attribute) and node.attr in BANNED:
                fails.append(f"{name}_attr_{node.attr}")
    return fails
