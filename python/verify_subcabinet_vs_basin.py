#!/usr/bin/env python3
"""Adversarial checks for the sub-cabinet bakeoff.

Fresh blind seed 7 is a separate scored-protocol run. This file also
reads the rollout source and refuses a rebuild hiding inside it.
"""

from __future__ import annotations

import ast
import os
import textwrap

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from imm_subcabinet_basin.model import Transition, rollout  # noqa: E402


BANNED = ("rebuild", "pack_cs", "decode", "apply_law", "snap")


def source_audit() -> list[str]:
    fails = []
    texts = {
        "rollout": inspect.getsource(rollout),
        "forward": inspect.getsource(Transition.forward),
    }
    for name, src in texts.items():
        tree = ast.parse(textwrap.dedent(src))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in BANNED:
                fails.append(f"{name}_names_{node.id}")
            if isinstance(node, ast.Attribute) and node.attr in BANNED:
                fails.append(f"{name}_attr_{node.attr}")
    return fails


def main() -> None:
    fails = source_audit()
    if fails:
        raise SystemExit("source audit hard fails: " + ", ".join(fails))
    print("source_audit_ok")


if __name__ == "__main__":
    main()
