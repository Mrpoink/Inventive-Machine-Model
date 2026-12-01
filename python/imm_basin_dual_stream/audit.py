"""Refuse a rebuild, a law index, or a snap inside the emission."""

from __future__ import annotations

import ast
import inspect
import textwrap

from imm_basin_dual_stream.model import Emission, rollout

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
        "forward": inspect.getsource(Emission.forward),
        "backward": inspect.getsource(Emission.backward),
        "rollout": inspect.getsource(rollout),
    }
    for name, src in texts.items():
        tree = ast.parse(textwrap.dedent(src))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in BANNED:
                fails.append(f"{name}_names_{node.id}")
            if isinstance(node, ast.Attribute) and node.attr in BANNED:
                fails.append(f"{name}_attr_{node.attr}")
    return fails
