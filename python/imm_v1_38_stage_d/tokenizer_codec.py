"""Lossless UTF-8 & Python-indentation-preserving codec wrapping frozen tokenizer_1_19.json."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from imm_v1_19_ext.datasets_1_19 import BOS_ID, DEFAULT_DATASET_DIR, EOS_ID, PAD_ID, SEP_ID, VOCAB_SIZE

DEFAULT_TOKENIZER_PATH = DEFAULT_DATASET_DIR / "tokenizer_1_19.json"
EXPECTED_TOKENIZER_SHA256 = "89b4e26d95f48a3ada7fffac2b08b32da76188b6766f23cb7d72dcd01714e82a"
BASE_BPE_VOCAB_LIMIT = 527
BYTE_FALLBACK_BASE = 528  # 528..783 reserved for lossless UTF-8 bytes inside VOCAB_SIZE=2048


class StageDTokenizerCodec:
    """Deterministic reversible codec on top of frozen tokenizer_1_19.json within vocab_size=2048."""

    def __init__(self, tok_path: Path | str = DEFAULT_TOKENIZER_PATH) -> None:
        if EOS_ID == PAD_ID or int(EOS_ID) != 3 or int(PAD_ID) != 0:
            raise AssertionError(f"Expected EOS_ID=3 != PAD_ID=0, got EOS_ID={EOS_ID}, PAD_ID={PAD_ID}")
        self.tok_path = Path(tok_path)
        if not self.tok_path.exists():
            raise FileNotFoundError(f"Frozen tokenizer missing: {self.tok_path}")
        self.sha256 = hashlib.sha256(self.tok_path.read_bytes()).hexdigest()
        if self.sha256 != EXPECTED_TOKENIZER_SHA256:
            raise ValueError(
                f"tokenizer_1_19.json SHA mismatch: {self.sha256} != {EXPECTED_TOKENIZER_SHA256}"
            )
        self.tok = Tokenizer.from_file(str(self.tok_path))
        self.vocab_size = int(VOCAB_SIZE)
        self.safe_ascii: set[str] = {
            chr(c)
            for c in range(128)
            if self.tok.encode(chr(c)).ids and self.tok.decode(self.tok.encode(chr(c)).ids) == chr(c)
        }

    def encode(self, text: str) -> list[int]:
        """Encode arbitrary UTF-8 string losslessly into token IDs in [0, 2047]."""
        if not text:
            return []
        out: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            if text[i] in self.safe_ascii:
                j = i + 1
                while j < n and text[j] in self.safe_ascii:
                    j += 1
                seg = text[i:j]
                ids = self.tok.encode(seg).ids
                if ids and self.tok.decode(ids) == seg:
                    out.extend(int(t) for t in ids)
                else:
                    out.extend(BYTE_FALLBACK_BASE + b for b in seg.encode("utf-8"))
                i = j
            else:
                j = i + 1
                while j < n and text[j] not in self.safe_ascii:
                    j += 1
                seg = text[i:j]
                out.extend(BYTE_FALLBACK_BASE + b for b in seg.encode("utf-8"))
                i = j
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back into exact UTF-8 text."""
        parts: list[str] = []
        bpe_buf: list[int] = []
        byte_buf = bytearray()

        def _flush_bpe() -> None:
            if bpe_buf:
                parts.append(self.tok.decode(bpe_buf))
                bpe_buf.clear()

        def _flush_bytes() -> None:
            if byte_buf:
                parts.append(bytes(byte_buf).decode("utf-8", errors="replace"))
                byte_buf.clear()

        for raw_tid in ids:
            tid = int(raw_tid)
            if tid in (PAD_ID, BOS_ID, SEP_ID, EOS_ID):
                if not skip_special_tokens:
                    _flush_bpe()
                    _flush_bytes()
                    parts.append({PAD_ID: "<PAD>", BOS_ID: "<BOS>", SEP_ID: "<SEP>", EOS_ID: "<EOS>"}[tid])
                continue
            if 4 <= tid < BASE_BPE_VOCAB_LIMIT:
                _flush_bytes()
                bpe_buf.append(tid)
            elif BYTE_FALLBACK_BASE <= tid < BYTE_FALLBACK_BASE + 256:
                _flush_bpe()
                byte_buf.append(tid - BYTE_FALLBACK_BASE)
        _flush_bpe()
        _flush_bytes()
        return "".join(parts)

    def encode_chat_turns(
        self,
        turns: list[dict[str, str]],
        add_bos: bool = True,
    ) -> dict[str, Any]:
        """Encode multi-turn dialogue with strict assistant-only loss mask (EOS included)."""
        full_ids: list[int] = [BOS_ID] if add_bos else []
        loss_mask: list[bool] = [False] if add_bos else []
        turn_spans: list[dict[str, Any]] = []

        for idx, turn in enumerate(turns):
            role = str(turn["role"]).strip().lower()
            content = str(turn["content"])
            prefix_str = f"{'\n' if (idx > 0) else ''}{role.capitalize()}: "
            prefix_ids = self.encode(prefix_str)
            body_ids = self.encode(content) + [EOS_ID]
            is_asst = role == "assistant"

            start_idx = len(full_ids)
            full_ids.extend(prefix_ids)
            loss_mask.extend([False] * len(prefix_ids))
            body_start = len(full_ids)
            full_ids.extend(body_ids)
            loss_mask.extend([is_asst] * len(body_ids))
            end_idx = len(full_ids)

            turn_spans.append(
                {
                    "turn_idx": idx,
                    "role": role,
                    "start": start_idx,
                    "body_start": body_start,
                    "end": end_idx,
                }
            )
        return {
            "full_ids": full_ids,
            "assistant_only_loss_mask": loss_mask,
            "turn_spans": turn_spans,
        }

    def encode_chat_prompt(
        self,
        turns: list[dict[str, str]],
        add_bos: bool = True,
    ) -> list[int]:
        """Encode prompt turns identically to encode_chat_turns and open '\\nAssistant: '."""
        full_ids: list[int] = [BOS_ID] if add_bos else []
        for idx, turn in enumerate(turns):
            role = str(turn["role"]).strip().lower()
            content = str(turn["content"])
            prefix_str = f"{'\n' if (idx > 0) else ''}{role.capitalize()}: "
            full_ids.extend(self.encode(prefix_str))
            full_ids.extend(self.encode(content))
            full_ids.append(EOS_ID)
        open_str = "\nAssistant: " if turns else "Assistant: "
        full_ids.extend(self.encode(open_str))
        return full_ids

    def encode_turn_delta(
        self,
        role: str,
        content: str,
        open_assistant: bool = True,
    ) -> list[int]:
        """Encode one incremental turn delta '\\nRole: content<EOS>' (+ optional '\\nAssistant: ')."""
        role_norm = str(role).strip().lower()
        prefix_str = f"\n{role_norm.capitalize()}: "
        out = self.encode(prefix_str) + self.encode(str(content)) + [EOS_ID]
        if open_assistant:
            out.extend(self.encode("\nAssistant: "))
        return out

    def decode_until_eos(self, ids: list[int]) -> str:
        """Slice ids strictly before the first EOS_ID (if present) and decode with skip_special_tokens=True."""
        trimmed: list[int] = []
        for raw_tid in ids:
            tid = int(raw_tid)
            if tid == EOS_ID:
                break
            trimmed.append(tid)
        return self.decode(trimmed, skip_special_tokens=True)
