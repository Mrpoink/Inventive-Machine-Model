"""Paths for the IMM-54 hostile-review scripts.

The reviewed experiments live on unmerged branches, so each script runs against
detached worktrees of those branches (override with env vars):

  IMM_AUDIT_DIR  cursor/hostile-overall-method-audit-6ba1 @ a5d0410 (PR #40)
  IMM_PUB_DIR    cursor/public-best-method-benchmark-b100 @ 12ee93e (PR #37)
  IMM_CES_DIR    cursor/contractive-es-emit-7c93 @ 5260b0b (PR #32)
  IMM_WORDS      dwyl english-words words_alpha.txt (370,105 lines)
  IMM_REVIEW_OUT output directory for the JSON artifacts
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDIT_DIR = Path(os.environ.get("IMM_AUDIT_DIR", "/tmp/imm/audit"))
PUB_DIR = Path(os.environ.get("IMM_PUB_DIR", "/tmp/imm/pub"))
CES_DIR = Path(os.environ.get("IMM_CES_DIR", "/tmp/imm/ces7c93"))
WORDS = Path(os.environ.get("IMM_WORDS", "/tmp/words_alpha.txt"))
OUT_DIR = Path(os.environ.get("IMM_REVIEW_OUT", HERE.parents[1] / "public" / "data" / "large_model_hostile_review"))

for _p in (str(HERE), str(AUDIT_DIR / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def out_path(name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR / name
