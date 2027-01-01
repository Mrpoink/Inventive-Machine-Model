"""IMM v1.40 Zero-Crutch Architecture, Triton 3.9.0 Kernels & 150M Napkin Suite."""

from __future__ import annotations

SIGNED_BY_MODEL = "Gemini 4 Flash"
VOCAB_SIZE_V140 = 16384
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
SEP_ID = 4

__all__ = [
    "BOS_ID",
    "EOS_ID",
    "PAD_ID",
    "SEP_ID",
    "SIGNED_BY_MODEL",
    "UNK_ID",
    "VOCAB_SIZE_V140",
]
