"""Online sequence state: depth-keyed fast weights over a bracket stack.

Technique
    A nested token writes a value vector into ``S`` (and ``P``, when the
    writer is normalized RLS). The key is a stack-depth pointer, not a
    static character hash, so two frames at different depths do not share
    a key. Content, open-bracket type, and a polarity channel are packed
    into one value. ``β`` is chosen by the caller regime:

    * ``beta01`` clips ordinary writes to ``(0, 1]`` and cannot sign-flip.
    * ``beta02`` uses ``β = 2`` only on the flip opcode; other writes stay
      at ``β = 1`` (exact overwrite when the key is unit and the writer is
      the Delta step).

    Refactored from the codec, ``depth_key``, ``choose_beta``, and the
    per-token write loop in ``python/experiment_sequence_delta_dynamics.py``
    and ``run_sequence`` in ``python/mechanism_claim_fixes/fused_nrls.py``.

Status
    Dynamic depth keys are the sequence-state mechanism that was compared
    with static character keys. They are a coding proxy on a synthetic
    bracket language, not a general program executor. The ``β ≤ 2`` spectral
    bound is not sufficient for multi-step law rollout
    (SPECTRAL-BOUND-SUFFICIENT is FALSIFIED). Nonlinear laws and chains
    withheld from the demos also fail.
"""

from __future__ import annotations

import numpy as np

from imm.delta_hebbian import hebbian_step, seq_delta_step, unit
from imm.nrls import init_state, nrls_step

OPEN = {"(": ")", "[": "]", "{": "}"}
CLOSE = {v: k for k, v in OPEN.items()}
CONTENT_CHARS = [chr(ord("A") + i) for i in range(16)]
FLIP_CHAR = "!"
MAX_DEPTH = 8
D_KEY = 32
D_VAL = 28
POL_IDX = MAX_DEPTH + 3 + len(CONTENT_CHARS)


def depth_key(depth: int, d: int = D_KEY) -> np.ndarray:
    """One-hot depth plus a Fourier tail so nearby depths stay apart."""
    v = np.zeros(d, dtype=np.float64)
    if 0 <= depth < d:
        v[depth] = 1.0
    phase = 2.0 * np.pi * (depth + 1) / (MAX_DEPTH + 2)
    for i in range(d // 2):
        v[d // 2 + i] = np.cos((i + 1) * phase)
    return unit(v)


def pol_key(depth: int) -> np.ndarray:
    return unit(np.roll(depth_key(max(depth, 1)), D_KEY // 2))


def encode_value(
    depth: int,
    open_ch: str | None,
    content_id: int | None,
    polarity: float = 1.0,
) -> np.ndarray:
    v = np.zeros(D_VAL, dtype=np.float64)
    if 0 <= depth < MAX_DEPTH:
        v[depth] = 1.0
    if open_ch in OPEN:
        oi = list(OPEN.keys()).index(open_ch)
        v[MAX_DEPTH + oi] = 1.0
    if content_id is not None and 0 <= content_id < len(CONTENT_CHARS):
        v[MAX_DEPTH + 3 + content_id] = 1.0
    v[POL_IDX] = float(polarity)
    return v


def decode_depth(v: np.ndarray) -> int:
    return int(np.argmax(v[:MAX_DEPTH]))


def decode_open(v: np.ndarray) -> str:
    oi = int(np.argmax(v[MAX_DEPTH : MAX_DEPTH + 3]))
    return list(OPEN.keys())[oi]


def decode_content(v: np.ndarray) -> int:
    return int(np.argmax(v[MAX_DEPTH + 3 : MAX_DEPTH + 3 + len(CONTENT_CHARS)]))


def decode_polarity(v: np.ndarray, tol: float = 1e-3) -> float:
    """Strict sign. ``|y| < tol`` abstains as ``0`` so an erase is not a sign."""
    value = float(v[POL_IDX])
    if abs(value) < tol:
        return 0.0
    return float(np.sign(value))


def choose_beta(regime: str, is_overwrite: bool, is_close: bool, is_flip: bool = False) -> float:
    """β schedule. Unknown regimes raise; there is no silent default."""
    del is_close  # close uses the overwrite flag; kept so call sites match the source
    if regime == "beta01":
        if is_flip:
            return 1.0
        if is_overwrite:
            return 0.85
        return 1.0
    if regime == "beta02":
        if is_flip:
            return 2.0
        return 1.0
    raise ValueError(regime)


class SequenceMemory:
    """``(S, P)`` plus the bracket stack. One writer for the whole pass."""

    def __init__(self, writer: str = "delta") -> None:
        if writer not in ("delta", "hebbian", "nrls"):
            raise ValueError(writer)
        self.writer = writer
        self.s, self.p = init_state(D_VAL, D_KEY)
        self.stack: list[tuple[str, int | None, float]] = []
        self.written: set[int] = set()

    def write(self, k: np.ndarray, v: np.ndarray, beta: float) -> None:
        if self.writer == "delta":
            self.s = seq_delta_step(self.s, k, v, beta)
            return
        if self.writer == "hebbian":
            self.s = hebbian_step(self.s, k, v)
            return
        if self.writer == "nrls":
            self.s, self.p = nrls_step(self.s, self.p, k, v, beta)
            return
        raise ValueError(self.writer)

    def read(self) -> np.ndarray:
        """Value at the current stack top. Empty stack is the zero-depth code."""
        if not self.stack:
            return encode_value(0, None, None, polarity=0.0)
        depth = len(self.stack)
        y = (self.s @ unit(depth_key(depth))).copy()
        y[POL_IDX] = (self.s @ unit(pol_key(depth)))[POL_IDX]
        return y

    def step(self, ch: str, regime: str = "beta02") -> np.ndarray:
        """Consume one token and return the read after the write."""
        depth_before = len(self.stack)
        k = depth_key(depth_before + 1) if ch in OPEN else depth_key(max(depth_before, 1))
        if ch in OPEN:
            new_depth = depth_before + 1
            beta = choose_beta(regime, is_overwrite=new_depth in self.written, is_close=False)
            self.write(k, encode_value(new_depth, ch, None, polarity=0.0), beta)
            polarity = np.zeros(D_VAL, dtype=np.float64)
            polarity[POL_IDX] = 1.0
            self.write(pol_key(new_depth), polarity, 1.0)
            self.stack.append((ch, None, 1.0))
            self.written.add(new_depth)
        elif ch in CONTENT_CHARS:
            cid = CONTENT_CHARS.index(ch)
            if self.stack:
                open_ch, _, pol = self.stack[-1]
                self.stack[-1] = (open_ch, cid, pol)
                v = encode_value(len(self.stack), open_ch, cid, polarity=0.0)
            else:
                v = encode_value(0, None, cid, polarity=0.0)
            beta = choose_beta(regime, is_overwrite=True, is_close=False)
            self.write(k, v, beta)
        elif ch == FLIP_CHAR:
            if self.stack:
                open_ch, cid, pol = self.stack[-1]
                self.stack[-1] = (open_ch, cid, -pol)
                beta = choose_beta(regime, is_overwrite=False, is_close=False, is_flip=True)
                self.write(pol_key(len(self.stack)), np.zeros(D_VAL, dtype=np.float64), beta)
        elif ch in CLOSE:
            if self.stack:
                self.stack.pop()
                if self.stack:
                    open_ch, cid, _pol = self.stack[-1]
                    v = encode_value(len(self.stack), open_ch, cid, polarity=0.0)
                else:
                    v = encode_value(0, None, None, polarity=0.0)
                beta = choose_beta(regime, is_overwrite=True, is_close=True)
                self.write(k, v, beta)
        else:
            raise ValueError(ch)
        return self.read()
