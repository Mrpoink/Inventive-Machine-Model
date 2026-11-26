"""Paths and environment pins for the mechanism-claim fixes.

Run a script from anywhere: python python/mechanism_claim_fixes/<script>.py

  IMM_WORDS    dwyl english-words words_alpha.txt (370,105 lines) for the half_icl world
  IMM_MCF_OUT  output directory (default public/data/mechanism_claim_fixes)

build_open_english_tokenizer silently prefers /tmp/words_20k.txt when that file
exists, and the published half_icl numbers were produced with it present.
pin_word_lists() copies the vendored python/data/words_20k.txt there and refuses
any other content, so a run cannot drift onto a different vocabulary.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON_DIR = HERE.parent
REPO = PYTHON_DIR.parent
WORDS = Path(os.environ.get("IMM_WORDS", "/tmp/words_alpha.txt"))
WORDS_MD5 = "661e2ca16dc02d97cdce3e9ec0a4b74a"
WORDS_20K_VENDORED = PYTHON_DIR / "data" / "words_20k.txt"
WORDS_20K_TMP = Path("/tmp/words_20k.txt")
WORDS_20K_MD5 = "c0190594b2a3a30a89bd0367b0892e0e"
OUT_DIR = Path(os.environ.get("IMM_MCF_OUT", REPO / "public" / "data" / "mechanism_claim_fixes"))

for _p in (str(HERE), str(PYTHON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def pin_word_lists() -> dict:
    if not WORDS.exists():
        raise FileNotFoundError(f"{WORDS} missing; download dwyl words_alpha.txt or set IMM_WORDS")
    if md5(WORDS) != WORDS_MD5:
        raise RuntimeError(f"{WORDS} md5 {md5(WORDS)} != {WORDS_MD5}")
    if not WORDS_20K_TMP.exists():
        shutil.copyfile(WORDS_20K_VENDORED, WORDS_20K_TMP)
    if md5(WORDS_20K_TMP) != WORDS_20K_MD5:
        raise RuntimeError(f"{WORDS_20K_TMP} differs from the vendored words_20k.txt")
    return {"words_alpha": str(WORDS), "words_alpha_md5": WORDS_MD5, "words_20k": str(WORDS_20K_TMP), "words_20k_md5": WORDS_20K_MD5}


def out_path(name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR / name
