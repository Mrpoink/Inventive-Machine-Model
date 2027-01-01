"""IMM v1.38 Stage E: 16,384-BPE Modern General Mixture & Zero-Shot Benchmark Suite."""

from __future__ import annotations

SIGNED_BY_MODEL = "Gemini 4 Flash"
VOCAB_SIZE_E = 16384
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3

SPECIAL_TOKENS_E: tuple[str, ...] = (
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<UNK>",
    "<USER>",
    "<ASST>",
    "<SYS>",
    "<THOUGHT>",
    "<ANS>",
    "<TOOL>",
    "<CODE>",
)

STAGE_E_ARMS: tuple[tuple[str, str], ...] = (
    ("IMM-PureLM", "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1"),
    ("GatedDeltaNet-Fair-LM", "gated_deltanet_fair_lm"),
    ("CausalTF-RoPE-Fair-LM", "causal_tf_rope_fair_lm"),
)

__all__ = [
    "BOS_ID",
    "EOS_ID",
    "PAD_ID",
    "SIGNED_BY_MODEL",
    "SPECIAL_TOKENS_E",
    "STAGE_E_ARMS",
    "UNK_ID",
    "VOCAB_SIZE_E",
]
