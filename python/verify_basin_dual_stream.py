#!/usr/bin/env python3
"""Source audit for the basin / dual-stream emission.

The rollout and the emission forward are not allowed to name a rebuild,
a decode, a law step, or a snap.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from imm_basin_dual_stream.audit import source_audit  # noqa: E402


def main() -> None:
    fails = source_audit()
    if fails:
        raise SystemExit("source audit hard fails: " + ", ".join(fails))
    print("source_audit_ok")


if __name__ == "__main__":
    main()
