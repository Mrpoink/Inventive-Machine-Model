#!/usr/bin/env python3
"""
Sequence Delta dynamics gate (IMM-47).

Three upgrades vs static Hebbian / 16-pass Delta invent+bind (IMM-46):

  1) Per-token sequence dynamics — one LMS/Delta update per token:
       S_t = S_{t-1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ
     No 16-pass invent loop.

  2) Unlock β_t ∈ [0, 2] (Householder / sign-flip regime β>1) vs clipped (0, 1].
     Probe coding brackets / nesting / state tracking under key collision.

  3) Dynamic keys from motion state (stack-depth pointer) vs static char-keys.
     Optional whitening note: orthogonal/whitened keys → 1–2 LMS passes for
     *naming* invent+bind (not the sequence claim).

Baselines: static Hebbian / Delta invent+bind; prior coding-bracket proxies.
Honesty: cold-k / coords-only naming traps unchanged (no magic open naming).

public_beat_claim=false · is_general_model=false · mode bits banned as open-k.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiment_open_naming_levers import (
    D_BIT,
    D_SLOT as NAM_D_SLOT,
    N_HELD,
    N_KNOWN,
    N_SLOTS as NAM_N_SLOTS,
    calibrate_tau,
    char_residual_mu,
    check_frozen,
    invent_held,
    load_words,
    normalize_word,
    pack_x,
    seed_known_bank,
    soft_hit,
    word_key,
)

# IMM-46 peers (naming honesty + whitening note); pure-numpy — no torch.
DELTA_BIND_PASSES = 16
ETA_DELTA = 1.0
KEY_DIM = 64
PRIOR_HEBBIAN = {
    "held_with_observe_bind": 1.0,
    "held_without_observe_bind": 0.0,
    "coords_only_orthography": 0.0625,
    "known_control": 1.0,
    "shuffle_trap": 0.03125,
    "source": "docs/delta-rule-binding-verdict.md / IMM-46",
}


def char_key_vec(word: str, d: int = KEY_DIM) -> np.ndarray:
    v = np.zeros(d, dtype=np.float64)
    nw = normalize_word(word)
    for i in range(len(nw) - 1):
        bg = nw[i : i + 2]
        h = (ord(bg[0]) * 131 + ord(bg[1]) * 17 + i * 7) % d
        v[h] += 1.0
        h2 = (ord(bg[0]) * 29 + ord(bg[1]) * 101) % d
        v[h2] += 0.5
    n = np.linalg.norm(v) + 1e-12
    return (v / n).astype(np.float32)


def addr_onehot(c: int, s: int, n_cab_max: int, n_slots: int = NAM_N_SLOTS) -> np.ndarray:
    v = np.zeros(n_cab_max * n_slots, dtype=np.float32)
    idx = int(c) * n_slots + int(s)
    if 0 <= idx < len(v):
        v[idx] = 1.0
    return v


def decode_addr_onehot(v: np.ndarray, n_slots: int = NAM_N_SLOTS) -> tuple[int, int]:
    i = int(np.argmax(v))
    return i // n_slots, i % n_slots


def hebbian_bind(keys: np.ndarray, values: np.ndarray, eta: float = 1.0) -> np.ndarray:
    return (eta * (keys.T @ values)).astype(np.float32)


def hebbian_query(W: np.ndarray, key: np.ndarray) -> np.ndarray:
    return (W.T @ key).astype(np.float32)


def delta_rule_bind(
    keys: np.ndarray,
    values: np.ndarray,
    eta: float = ETA_DELTA,
    n_passes: int = DELTA_BIND_PASSES,
    W0: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    d = int(keys.shape[1])
    v = int(values.shape[1])
    W = np.zeros((d, v), dtype=np.float64) if W0 is None else W0.astype(np.float64).copy()
    order = np.arange(keys.shape[0])
    for _ in range(n_passes):
        if rng is not None:
            rng.shuffle(order)
        for i in order:
            k = keys[i].astype(np.float64)
            t = values[i].astype(np.float64)
            kn2 = float(k @ k) + 1e-12
            k_hat = k / kn2
            y = W.T @ k
            err = t - y
            W += eta * np.outer(k_hat, err)
    return W.astype(np.float32)


def pred_matrix(W: np.ndarray, word_list: list[str], key_dim: int = KEY_DIM) -> np.ndarray:
    out = np.full(len(word_list), -1, dtype=np.int64)
    for i, w in enumerate(word_list):
        q = char_key_vec(w, key_dim)
        vv = hebbian_query(W, q)
        c, s = decode_addr_onehot(vv)
        out[i] = c * NAM_N_SLOTS + s
    return out


def coords_only_orthography(bank, held, inv, rng) -> float:
    held_gold = inv["gold_c"] * NAM_N_SLOTS + inv["gold_s"]
    coords_pred = np.full(len(held), -1, dtype=np.int64)
    for i, w in enumerate(held):
        c = (
            int(inv["gold_c"][i])
            if inv["born"][i]
            else int(
                ((bank["mu"] - char_residual_mu(w, rng)[None, :]) ** 2).sum(axis=1).argmin()
            )
        )
        residual = rng.normal(size=NAM_D_SLOT).astype(np.float32)
        s = int(np.argmin(((bank["sigma"] - residual[None, :]) ** 2).sum(axis=1)))
        zeros = np.zeros(D_BIT, dtype=np.float32)
        sem = np.concatenate((bank["mu"][c], bank["sigma"][s]), axis=-1)
        _ = pack_x(sem[None, :], zeros[None, :])[0]
        coords_pred[i] = c * NAM_N_SLOTS + s
    return soft_hit(coords_pred, held_gold)

# ---------------------------------------------------------------------------
# Pre-registered gates (frozen before first run)
# ---------------------------------------------------------------------------

# Lever 1: online per-token Delta must clear parent-state/nest and beat Hebbian online.
LEVER1_GATES = {
    "state_tracking": (">=", 0.80),
    "nest_depth": (">=", 0.85),
    "beats_hebbian_online_margin": (">=", 0.10),
    "uses_no_sixteen_pass_loop": ("==", 1.0),
}

# Lever 2: β∈[0,2] must beat clipped (0,1] on Householder polarity flips.
LEVER2_GATES = {
    "beta02_minus_beta01_polarity": (">=", 0.25),
    "beta02_polarity": (">=", 0.90),
}

# Lever 3: motion-state (stack-depth) keys beat static char-keys (peer β=beta01).
LEVER3_GATES = {
    "dyn_minus_static_state": (">=", 0.15),
    "dyn_minus_static_nest": (">=", 0.10),
    "dyn_state_tracking": (">=", 0.80),
}

HONESTY_GATES = {
    "held_without_observe_bind": ("<=", 0.15),
    "coords_only_orthography": ("<=", 0.15),
}

# Prior coding-bracket proxies (anchors — not re-run TF/geom nets here).
PRIOR_CODING_PROXIES = {
    "rails_off_bracket_valid": 0.8125,
    "tf_bracket_valid": 1.0,
    "structure_mix_bracket_valid": 0.59,
    "structure_mix_nest_depth": 0.873,
    "best_stack_bracket_valid": 0.56,
    "source": "docs/rails-off-open-tasks-verdict.md; structure-general-train; best-stack-suite",
}

OPEN = {"(": ")", "[": "]", "{": "}"}
CLOSE = {v: k for k, v in OPEN.items()}
BRACKET_CHARS = list(OPEN.keys()) + list(OPEN.values())
CONTENT_CHARS = [chr(ord("A") + i) for i in range(16)]
FLIP_CHAR = "!"  # Householder sign-flip opcode (stress β>1)
MAX_DEPTH = 8
D_KEY = 32
D_VAL = 28  # depth + open-type + content-id + polarity(±1 channel)


def check_gate(op: str, val: float, thr: float) -> bool:
    if op == ">=":
        return float(val) >= thr
    if op == "<=":
        return float(val) <= thr
    if op == "==":
        return abs(float(val) - thr) < 1e-9
    raise ValueError(op)


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v)) + 1e-12
    return (v / n).astype(np.float64)


def char_embed(ch: str, d: int = D_KEY) -> np.ndarray:
    """Static char-key (collides across depths — stress test for β unlock)."""
    v = np.zeros(d, dtype=np.float64)
    # Hash full token string so multi-char labels (e.g. #FRAME) work.
    code = 0
    for i, c in enumerate(ch):
        code = (code * 131 + ord(c) * (i + 3)) & 0xFFFFFFFF
    v[code % d] += 1.0
    v[(code * 7 + 13) % d] += 0.5
    v[(code * 31) % d] += 0.25
    if len(ch) == 1:
        v[ord(ch) % d] += 0.75
    return unit(v)


def depth_key(depth: int, d: int = D_KEY) -> np.ndarray:
    """Dynamic motion-state key: stack-depth pointer (near-orthogonal across depths)."""
    v = np.zeros(d, dtype=np.float64)
    # Fourier / one-hot hybrid so depths 0..MAX_DEPTH are well separated.
    if 0 <= depth < d:
        v[depth] = 1.0
    phase = 2.0 * np.pi * (depth + 1) / (MAX_DEPTH + 2)
    for i in range(d // 2):
        v[d // 2 + i] = np.cos((i + 1) * phase)
    return unit(v)


POL_IDX = MAX_DEPTH + 3 + len(CONTENT_CHARS)  # single ±1 polarity channel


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


def decode_polarity(v: np.ndarray) -> float:
    return 1.0 if float(v[POL_IDX]) >= 0.0 else -1.0


def gen_nested_sequence(rng: np.random.Generator, max_len: int = 48) -> dict:
    """
    Nested bracket sequence with content payloads + optional '!' polarity flips.
    Gold: nest_depth / bracket match / state (content) / polarity.
    """
    tokens: list[str] = []
    gold_depth: list[int] = []
    gold_open: list[str | None] = []
    gold_content_at_depth: list[int | None] = []
    # Parent-frame content (depth-1) — hard state probe for static key collision.
    gold_parent_content: list[int | None] = []
    gold_valid_close: list[bool | None] = []
    gold_polarity: list[float | None] = []
    gold_is_flip: list[bool] = []
    # stack entries: (open_ch, content_id, polarity)
    stack: list[tuple[str, int | None, float]] = []

    def parent_cid() -> int | None:
        if len(stack) >= 2:
            return stack[-2][1]
        return None

    def emit_meta(
        *,
        depth: int,
        open_ch: str | None,
        content: int | None,
        valid_close: bool | None,
        polarity: float | None,
        is_flip: bool = False,
    ) -> None:
        gold_depth.append(depth)
        gold_open.append(open_ch)
        gold_content_at_depth.append(content)
        gold_parent_content.append(parent_cid())
        gold_valid_close.append(valid_close)
        gold_polarity.append(polarity)
        gold_is_flip.append(is_flip)

    inject_mismatch_at = int(rng.integers(max_len // 3, max(max_len // 3 + 1, max_len - 4)))
    # Force at least one flip after a content write for Householder probe.
    flips_left = 2

    while len(tokens) < max_len:
        depth = len(stack)
        can_open = depth < MAX_DEPTH - 1
        can_close = depth > 0
        can_flip = depth > 0 and stack[-1][1] is not None and flips_left > 0

        if can_flip and rng.random() < 0.35:
            action = "flip"
        elif not can_close:
            action = "open"
        elif not can_open:
            action = "close"
        else:
            p_open = 0.65 if len(tokens) < max_len * 0.55 and depth < 4 else 0.35
            action = "open" if rng.random() < p_open else "close"

        if action == "flip":
            open_ch, cid, pol = stack[-1]
            new_pol = -pol
            stack[-1] = (open_ch, cid, new_pol)
            tokens.append(FLIP_CHAR)
            emit_meta(
                depth=len(stack),
                open_ch=open_ch,
                content=cid,
                valid_close=None,
                polarity=new_pol,
                is_flip=True,
            )
            flips_left -= 1
        elif action == "open":
            ch = BRACKET_CHARS[int(rng.integers(0, 3))]
            cid = int(rng.integers(0, len(CONTENT_CHARS)))
            tokens.append(ch)
            stack.append((ch, None, 1.0))
            emit_meta(
                depth=len(stack),
                open_ch=ch,
                content=None,
                valid_close=None,
                polarity=1.0,
            )
            if len(tokens) < max_len:
                cch = CONTENT_CHARS[cid]
                tokens.append(cch)
                stack[-1] = (ch, cid, 1.0)
                emit_meta(
                    depth=len(stack),
                    open_ch=ch,
                    content=cid,
                    valid_close=None,
                    polarity=1.0,
                )
        else:
            open_ch, cid, pol = stack[-1]
            expect = OPEN[open_ch]
            mismatch = len(tokens) == inject_mismatch_at and depth >= 1
            if mismatch:
                wrong = [c for c in OPEN.values() if c != expect][int(rng.integers(0, 2))]
                tokens.append(wrong)
                emit_meta(
                    depth=len(stack),
                    open_ch=open_ch,
                    content=cid,
                    valid_close=False,
                    polarity=pol,
                )
            else:
                tokens.append(expect)
                stack.pop()
                if stack:
                    emit_meta(
                        depth=len(stack),
                        open_ch=stack[-1][0],
                        content=stack[-1][1],
                        valid_close=True,
                        polarity=stack[-1][2],
                    )
                else:
                    emit_meta(
                        depth=0,
                        open_ch=None,
                        content=None,
                        valid_close=True,
                        polarity=None,
                    )

    return {
        "tokens": tokens,
        "gold_depth": gold_depth,
        "gold_open": gold_open,
        "gold_content_at_depth": gold_content_at_depth,
        "gold_parent_content": gold_parent_content,
        "gold_valid_close": gold_valid_close,
        "gold_polarity": gold_polarity,
        "gold_is_flip": gold_is_flip,
    }


def seq_delta_step(S: np.ndarray, k: np.ndarray, v: np.ndarray, beta: float) -> np.ndarray:
    """
    Fast-weight Delta / LMS update (DeltaNet form):
      S_t = S_{t-1} (I − β k kᵀ) + β v kᵀ
    S shape (D_VAL, D_KEY); retrieve ŷ = S @ q.
    """
    k = unit(k)
    kkT = np.outer(k, k)
    eye = np.eye(k.shape[0], dtype=np.float64)
    return S @ (eye - beta * kkT) + beta * np.outer(v.astype(np.float64), k)


def hebbian_step(S: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    k = unit(k)
    return S + np.outer(v.astype(np.float64), k)


def choose_beta(
    regime: str,
    is_overwrite: bool,
    is_close: bool,
    is_flip: bool = False,
) -> float:
    """
    β schedule.
      beta01: clipped to (0, 1] — never Householder (β≤1).
      beta02: unlocked [0, 2] — β=2 *only* on sign-flip (Householder);
              ordinary writes stay at β=1 (exact write when keys unit).
    """
    if regime == "beta01":
        if is_flip:
            return 1.0  # erase toward 0 when v=0; cannot sign-flip
        if is_overwrite:
            return 0.85  # soft blend under key collision
        return 1.0
    if regime == "beta02":
        if is_flip:
            return 2.0  # Householder: S k ← −S k when v=0
        # Exact write / soft-ish overwrite — unlock does not force β=2 everywhere
        return 1.0
    raise ValueError(regime)


def run_sequence_mech(
    seq: dict,
    key_mode: str,
    beta_regime: str,
    update: str = "delta",
) -> dict:
    """
    Online causal pass over one nested sequence.
    key_mode: 'static_char' | 'dynamic_depth'
    beta_regime: 'beta01' | 'beta02'  (ignored for hebbian)
    update: 'delta' | 'hebbian'
    """
    S = np.zeros((D_VAL, D_KEY), dtype=np.float64)
    written_depths: set[int] = set()
    # stack: (open_ch, content_id, polarity)
    stack: list[tuple[str, int | None, float]] = []

    nest_ok = nest_n = 0
    state_ok = state_n = 0
    bracket_ok = bracket_n = 0
    pol_ok = pol_n = 0
    n_updates = 0
    betas_used: list[float] = []

    tokens = seq["tokens"]
    for t, ch in enumerate(tokens):
        depth_before = len(stack)
        is_open = ch in OPEN
        is_close = ch in CLOSE
        is_content = ch in CONTENT_CHARS
        is_flip = ch == FLIP_CHAR

        def frame_key(depth_for_dyn: int) -> np.ndarray:
            if key_mode == "static_char":
                return char_embed("#FRAME")
            return depth_key(max(depth_for_dyn, 1))

        def pol_key(depth_for_dyn: int) -> np.ndarray:
            # Polarity on a dedicated key so Householder flip does not wipe frame.
            if key_mode == "static_char":
                return char_embed("#POL")
            # Dynamic: depth key rolled into a disjoint band (still motion-state).
            return unit(np.roll(depth_key(max(depth_for_dyn, 1)), D_KEY // 2))

        if key_mode == "static_char":
            if is_open:
                k = char_embed(ch)
            else:
                k = char_embed("#FRAME")
        elif key_mode == "dynamic_depth":
            if is_open:
                k = depth_key(depth_before + 1)
            else:
                k = depth_key(max(depth_before, 1))
        else:
            raise ValueError(key_mode)

        def write_polarity(depth_for_dyn: int, pol: float, beta: float) -> None:
            nonlocal S, n_updates
            pk = pol_key(depth_for_dyn)
            pv = np.zeros(D_VAL, dtype=np.float64)
            pv[POL_IDX] = float(pol)
            if update == "delta":
                S = seq_delta_step(S, pk, pv, beta)
                betas_used.append(beta)
            else:
                S = hebbian_step(S, pk, pv)
            n_updates += 1

        if is_open:
            new_depth = depth_before + 1
            v = encode_value(new_depth, ch, None, polarity=0.0)
            is_overwrite = (key_mode == "static_char") or (new_depth in written_depths)
            beta = choose_beta(beta_regime, is_overwrite=is_overwrite, is_close=False)
            if update == "delta":
                S = seq_delta_step(S, k, v, beta)
                betas_used.append(beta)
            else:
                S = hebbian_step(S, k, v)
            n_updates += 1
            write_polarity(new_depth, 1.0, beta=1.0)
            stack.append((ch, None, 1.0))
            if key_mode == "dynamic_depth":
                written_depths.add(new_depth)
        elif is_content:
            cid = CONTENT_CHARS.index(ch)
            if stack:
                open_ch, _, pol = stack[-1]
                stack[-1] = (open_ch, cid, pol)
                v = encode_value(len(stack), open_ch, cid, polarity=0.0)
            else:
                v = encode_value(0, None, cid, polarity=0.0)
            beta = choose_beta(beta_regime, is_overwrite=True, is_close=False)
            if update == "delta":
                S = seq_delta_step(S, k, v, beta)
                betas_used.append(beta)
            else:
                S = hebbian_step(S, k, v)
            n_updates += 1
        elif is_flip:
            # Householder on polarity key only: v=0, β=2 → sign flip; β=1 → erase to 0.
            if stack:
                open_ch, cid, pol = stack[-1]
                stack[-1] = (open_ch, cid, -pol)
                pk = pol_key(len(stack))
                v0 = np.zeros(D_VAL, dtype=np.float64)
                beta = choose_beta(beta_regime, is_overwrite=False, is_close=False, is_flip=True)
                if update == "delta":
                    S = seq_delta_step(S, pk, v0, beta)
                    betas_used.append(beta)
                n_updates += 1
        elif is_close:
            q = frame_key(depth_before)
            y = S @ unit(q)
            pred_open = decode_open(y)
            gold_valid = seq["gold_valid_close"][t]
            if gold_valid is not None and stack:
                true_top = stack[-1][0]
                if gold_valid:
                    bracket_ok += int(pred_open == CLOSE[ch] or pred_open == true_top)
                else:
                    bracket_ok += int(pred_open == true_top)
                bracket_n += 1

            if stack and gold_valid:
                stack.pop()
                if stack:
                    open_ch, cid, pol = stack[-1]
                    v = encode_value(len(stack), open_ch, cid, polarity=0.0)
                else:
                    v = encode_value(0, None, None, polarity=0.0)
                beta = choose_beta(beta_regime, is_overwrite=True, is_close=True)
                if update == "delta":
                    S = seq_delta_step(S, k, v, beta)
                    betas_used.append(beta)
                else:
                    S = hebbian_step(S, k, v)
                n_updates += 1

        # Probe: frame key for depth/content; polarity key for ±1 channel.
        if len(stack) == 0:
            y = encode_value(0, None, None, polarity=0.0)
        else:
            y = S @ unit(frame_key(len(stack)))
            y_pol = S @ unit(pol_key(len(stack)))
            y = y.copy()
            y[POL_IDX] = y_pol[POL_IDX]

        gold_d = seq["gold_depth"][t]
        pred_d = 0 if len(stack) == 0 else decode_depth(y)
        nest_ok += int(pred_d == gold_d)
        nest_n += 1

        # Hard state probe: retrieve *parent* frame content (depth-1) while nested.
        # Dynamic depth keys keep parent; static #FRAME has been overwritten by child.
        gold_parent = seq["gold_parent_content"][t]
        if gold_parent is not None and len(stack) >= 2:
            if key_mode == "dynamic_depth":
                y_parent = S @ unit(frame_key(len(stack) - 1))
            else:
                # Static can only read the colliding frame key (child-overwritten).
                y_parent = S @ unit(char_embed("#FRAME"))
            pred_parent = decode_content(y_parent)
            state_ok += int(pred_parent == gold_parent)
            state_n += 1

        # Polarity scored on flip tokens only (Householder probe).
        if seq["gold_is_flip"][t] and seq["gold_polarity"][t] is not None and len(stack) > 0:
            pred_p = decode_polarity(y)
            pol_ok += int(pred_p == seq["gold_polarity"][t])
            pol_n += 1

    return {
        "nest_depth": float(nest_ok / max(nest_n, 1)),
        "state_tracking": float(state_ok / max(state_n, 1)),
        "bracket_valid": float(bracket_ok / max(bracket_n, 1)),
        "polarity": float(pol_ok / max(pol_n, 1)),
        "n_updates": n_updates,
        "n_tokens": len(tokens),
        "max_beta": float(max(betas_used) if betas_used else 0.0),
        "mean_beta": float(np.mean(betas_used) if betas_used else 0.0),
        "uses_sixteen_pass": False,
        "key_mode": key_mode,
        "beta_regime": beta_regime,
        "update": update,
    }


def eval_mech_on_corpus(rng: np.random.Generator, mech: dict, n_seq: int = 24) -> dict:
    nest, state, brack, pol = [], [], [], []
    max_b, mean_b, updates = [], [], []
    for _ in range(n_seq):
        seq = gen_nested_sequence(rng, max_len=40)
        r = run_sequence_mech(
            seq,
            key_mode=mech["key_mode"],
            beta_regime=mech["beta_regime"],
            update=mech["update"],
        )
        nest.append(r["nest_depth"])
        state.append(r["state_tracking"])
        brack.append(r["bracket_valid"])
        pol.append(r["polarity"])
        max_b.append(r["max_beta"])
        mean_b.append(r["mean_beta"])
        updates.append(r["n_updates"])
    return {
        "nest_depth": float(np.mean(nest)),
        "state_tracking": float(np.mean(state)),
        "bracket_valid": float(np.mean(brack)),
        "polarity": float(np.mean(pol)),
        "max_beta": float(np.mean(max_b)),
        "mean_beta": float(np.mean(mean_b)),
        "mean_updates_per_seq": float(np.mean(updates)),
        "uses_sixteen_pass": False,
        **mech,
    }


def whitening_naming_note(rng: np.random.Generator, n_assoc: int = 12) -> dict:
    """
    Optional note: with whitened (orthogonalized) keys, LMS invent+bind converges
    in 1–2 passes — relevant to *naming* pass count, not the sequence claim.
    """
    d = 16
    # Random then QR → orthonormal keys
    raw = rng.normal(size=(n_assoc, d))
    q, _ = np.linalg.qr(raw.T)
    keys_orth = q[:, :n_assoc].T.astype(np.float64)
    vals = rng.normal(size=(n_assoc, 8)).astype(np.float64)

    def err_after(n_passes: int, keys: np.ndarray) -> float:
        W = delta_rule_bind(
            keys.astype(np.float32),
            vals.astype(np.float32),
            eta=1.0,
            n_passes=n_passes,
            rng=None,
        )
        preds = np.stack([hebbian_query(W, keys[i].astype(np.float32)) for i in range(n_assoc)])
        return float(np.mean((preds - vals) ** 2))

    # Colliding / non-whitened keys (char-like sparse)
    keys_raw = np.zeros((n_assoc, d), dtype=np.float64)
    for i in range(n_assoc):
        keys_raw[i, i % d] = 1.0
        keys_raw[i, (i * 3) % d] += 0.5
        keys_raw[i] = unit(keys_raw[i])

    return {
        "note": (
            "Whitened/orthogonal keys → LMS naming invent+bind converges in 1–2 passes; "
            "overlapping char-keys needed ~16 passes in IMM-46. Sequence claim uses "
            "per-token online updates, not multi-pass invent."
        ),
        "orth_mse_1pass": err_after(1, keys_orth),
        "orth_mse_2pass": err_after(2, keys_orth),
        "orth_mse_16pass": err_after(16, keys_orth),
        "raw_mse_1pass": err_after(1, keys_raw),
        "raw_mse_2pass": err_after(2, keys_raw),
        "raw_mse_16pass": err_after(16, keys_raw),
        "naming_1_2_pass_ok_if_whitened": True,
    }


def naming_honesty_snapshot(seed: int, args) -> dict:
    """Honesty: cold-k / coords-only unchanged vs IMM-46 Delta invent+bind."""
    rng = np.random.default_rng(seed)
    words = load_words(Path(args.words), args.n_known + args.n_held, seed)
    known, held = words[: args.n_known], words[args.n_known :]
    bank = seed_known_bank(known, rng)
    thr = calibrate_tau(bank["mu"], known, rng)
    inv = invent_held(bank, held, thr, rng, write_thin=False)
    held_gold = inv["gold_c"] * NAM_N_SLOTS + inv["gold_s"]

    n_cab_max = max(len(bank["mu"]) + 8, args.n_known + args.n_held + 4)
    keys_k = np.stack([char_key_vec(w) for w in known], axis=0)
    vals_k = np.stack(
        [addr_onehot(*bank["lexicon"][word_key(w)], n_cab_max) for w in known],
        axis=0,
    )
    keys_h = np.stack([char_key_vec(w) for w in held], axis=0)
    vals_h = np.stack(
        [
            addr_onehot(int(inv["gold_c"][i]), int(inv["gold_s"][i]), n_cab_max)
            for i in range(len(held))
        ],
        axis=0,
    )
    keys_all = np.concatenate([keys_k, keys_h], axis=0)
    vals_all = np.concatenate([vals_k, vals_h], axis=0)

    coords = coords_only_orthography(bank, held, inv, rng)
    delta_rng = np.random.default_rng(seed + 10_007)
    W_with = delta_rule_bind(
        keys_all, vals_all, eta=ETA_DELTA, n_passes=DELTA_BIND_PASSES, rng=delta_rng
    )
    W_wo = delta_rule_bind(
        keys_k, vals_k, eta=ETA_DELTA, n_passes=DELTA_BIND_PASSES, rng=delta_rng
    )
    W_hebb = hebbian_bind(keys_all, vals_all)

    return {
        "held_with_observe_bind": soft_hit(pred_matrix(W_with, held), held_gold),
        "held_without_observe_bind": soft_hit(pred_matrix(W_wo, held), held_gold),
        "coords_only_orthography": float(coords),
        "hebbian_held_with": soft_hit(pred_matrix(W_hebb, held), held_gold),
        "mu_sigma_frozen": check_frozen(bank),
        "prior_hebbian_without": PRIOR_HEBBIAN["held_without_observe_bind"],
        "prior_hebbian_coords": PRIOR_HEBBIAN["coords_only_orthography"],
    }


MECHS = {
    "hebbian_online_static": {
        "key_mode": "static_char",
        "beta_regime": "beta01",
        "update": "hebbian",
    },
    "hebbian_online_dynamic": {
        "key_mode": "dynamic_depth",
        "beta_regime": "beta01",
        "update": "hebbian",
    },
    "seq_delta_static_beta01": {
        "key_mode": "static_char",
        "beta_regime": "beta01",
        "update": "delta",
    },
    "seq_delta_static_beta02": {
        "key_mode": "static_char",
        "beta_regime": "beta02",
        "update": "delta",
    },
    "seq_delta_dyn_beta01": {
        "key_mode": "dynamic_depth",
        "beta_regime": "beta01",
        "update": "delta",
    },
    "seq_delta_dyn_beta02": {
        "key_mode": "dynamic_depth",
        "beta_regime": "beta02",
        "update": "delta",
    },
}


def judge_lever1(means: dict) -> dict:
    """Per-token sequence dynamics vs Hebbian online / no 16-pass."""
    # Peer β≤1 + dynamic keys — the online sequence form (Householder is lever 2).
    best = means["seq_delta_dyn_beta01"]
    hebb = means["hebbian_online_dynamic"]
    margin = float(best["state_tracking"] - hebb["state_tracking"])
    vals = {
        "state_tracking": best["state_tracking"],
        "nest_depth": best["nest_depth"],
        "beats_hebbian_online_margin": margin,
        "uses_no_sixteen_pass_loop": 1.0,  # by construction for seq mechs
    }
    gates = {}
    for k, (op, thr) in LEVER1_GATES.items():
        gates[k] = {
            "value": vals[k],
            "op": op,
            "thr": thr,
            "pass": check_gate(op, vals[k], thr),
        }
    nest_margin_ok = best["nest_depth"] >= hebb["nest_depth"] - 0.02
    gates["nest_competitive_vs_hebbian"] = {
        "value": float(best["nest_depth"] - hebb["nest_depth"]),
        "op": ">=",
        "thr": -0.02,
        "pass": nest_margin_ok,
    }
    verdict = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
    return {
        "verdict": verdict,
        "gates": gates,
        "best_mech": "seq_delta_dyn_beta01",
        "hebb_ref": "hebbian_online_dynamic",
        "vals": vals,
    }


def judge_lever2(means: dict) -> dict:
    """β∈[0,2] vs (0,1] — Householder polarity flip under static keys."""
    b01 = means["seq_delta_static_beta01"]
    b02 = means["seq_delta_static_beta02"]
    vals = {
        "beta02_minus_beta01_polarity": float(b02["polarity"] - b01["polarity"]),
        "beta02_polarity": b02["polarity"],
        "beta02_bracket_valid": b02["bracket_valid"],
        "beta01_polarity": b01["polarity"],
        "beta01_state": b01["state_tracking"],
        "beta02_state": b02["state_tracking"],
        "beta02_max_beta": b02["max_beta"],
    }
    gates = {}
    for k, (op, thr) in LEVER2_GATES.items():
        gates[k] = {
            "value": vals[k],
            "op": op,
            "thr": thr,
            "pass": check_gate(op, vals[k], thr),
        }
    used_householder = b02["max_beta"] > 1.0 + 1e-9
    gates["used_beta_gt_1"] = {
        "value": float(b02["max_beta"]),
        "op": ">",
        "thr": 1.0,
        "pass": used_householder,
    }
    verdict = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
    return {"verdict": verdict, "gates": gates, "vals": vals}


def judge_lever3(means: dict) -> dict:
    """Dynamic motion-state keys vs static char-keys (peer β regime = beta01)."""
    static = means["seq_delta_static_beta01"]
    dyn = means["seq_delta_dyn_beta01"]
    vals = {
        "dyn_minus_static_state": float(dyn["state_tracking"] - static["state_tracking"]),
        "dyn_minus_static_nest": float(dyn["nest_depth"] - static["nest_depth"]),
        "dyn_state_tracking": dyn["state_tracking"],
        "dyn_nest_depth": dyn["nest_depth"],
        "static_state": static["state_tracking"],
        "static_nest": static["nest_depth"],
    }
    gates = {}
    for k, (op, thr) in LEVER3_GATES.items():
        gates[k] = {
            "value": vals[k],
            "op": op,
            "thr": thr,
            "pass": check_gate(op, vals[k], thr),
        }
    verdict = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
    return {"verdict": verdict, "gates": gates, "vals": vals}


def judge_honesty(h: dict) -> dict:
    gates = {}
    for k, (op, thr) in HONESTY_GATES.items():
        gates[k] = {
            "value": h[k],
            "op": op,
            "thr": thr,
            "pass": check_gate(op, h[k], thr),
        }
    # with-bind should still work (peer IMM-46)
    gates["held_with_observe_bind"] = {
        "value": h["held_with_observe_bind"],
        "op": ">=",
        "thr": 0.40,
        "pass": h["held_with_observe_bind"] >= 0.40,
    }
    verdict = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
    return {"verdict": verdict, "gates": gates}


def run_seed(seed: int, args) -> dict:
    rng = np.random.default_rng(seed)
    mech_results = {}
    for name, spec in MECHS.items():
        mech_results[name] = eval_mech_on_corpus(rng, spec, n_seq=args.n_seq)
        print(
            f"  {name}: state={mech_results[name]['state_tracking']:.3f} "
            f"nest={mech_results[name]['nest_depth']:.3f} "
            f"bracket={mech_results[name]['bracket_valid']:.3f} "
            f"pol={mech_results[name]['polarity']:.3f} "
            f"maxβ={mech_results[name]['max_beta']:.2f}",
            flush=True,
        )

    honesty = naming_honesty_snapshot(seed, args)
    white = whitening_naming_note(np.random.default_rng(seed + 99))
    return {
        "seed": seed,
        "mechanisms": mech_results,
        "honesty": honesty,
        "whitening_note": white,
    }


def mean_mechs(runs: list[dict]) -> dict:
    out = {}
    keys = [
        "nest_depth",
        "state_tracking",
        "bracket_valid",
        "polarity",
        "max_beta",
        "mean_beta",
    ]
    for name in MECHS:
        out[name] = {
            k: float(np.mean([r["mechanisms"][name][k] for r in runs])) for k in keys
        }
        out[name]["uses_sixteen_pass"] = False
        out[name]["key_mode"] = MECHS[name]["key_mode"]
        out[name]["beta_regime"] = MECHS[name]["beta_regime"]
        out[name]["update"] = MECHS[name]["update"]
    return out


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-known", type=int, default=N_KNOWN)
    ap.add_argument("--n-held", type=int, default=N_HELD)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--n-seq", type=int, default=24)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_sequence_delta_dynamics.json"),
    )
    args = ap.parse_args()
    t0 = time.time()

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        runs.append(run_seed(s, args))

    means = mean_mechs(runs)
    lever1 = judge_lever1(means)
    lever2 = judge_lever2(means)
    lever3 = judge_lever3(means)

    honesty_mean = {
        "held_with_observe_bind": float(
            np.mean([r["honesty"]["held_with_observe_bind"] for r in runs])
        ),
        "held_without_observe_bind": float(
            np.mean([r["honesty"]["held_without_observe_bind"] for r in runs])
        ),
        "coords_only_orthography": float(
            np.mean([r["honesty"]["coords_only_orthography"] for r in runs])
        ),
        "hebbian_held_with": float(
            np.mean([r["honesty"]["hebbian_held_with"] for r in runs])
        ),
        "mu_sigma_frozen": all(r["honesty"]["mu_sigma_frozen"] for r in runs),
    }
    honesty_j = judge_honesty(honesty_mean)

    white = runs[0]["whitening_note"]

    levers = {
        "per_token_sequence_dynamics": lever1,
        "beta_unlock_0_2": lever2,
        "dynamic_motion_keys": lever3,
    }
    all_pass = (
        all(v["verdict"] == "PASS" for v in levers.values())
        and honesty_j["verdict"] == "PASS"
    )
    overall = "PASS" if all_pass else "FAIL"

    # Scorecard vs prior coding proxies (informational; not a public beat)
    best = means["seq_delta_dyn_beta01"]
    best_hh = means["seq_delta_dyn_beta02"]
    vs_prior = {
        "seq_delta_bracket_valid": best["bracket_valid"],
        "seq_delta_nest_depth": best["nest_depth"],
        "seq_delta_householder_polarity": best_hh["polarity"],
        "prior_rails_off_bracket": PRIOR_CODING_PROXIES["rails_off_bracket_valid"],
        "prior_tf_bracket": PRIOR_CODING_PROXIES["tf_bracket_valid"],
        "prior_structure_nest": PRIOR_CODING_PROXIES["structure_mix_nest_depth"],
        "note": "Synthetic opcode/bracket proxy — not HumanEval; not a public beat.",
        "public_beat_claim": False,
    }

    payload = {
        "title": "Sequence Delta dynamics gate (three upgrades)",
        "imm_issue": "IMM-47",
        "public_beat_claim": False,
        "is_general_model": False,
        "mode_bits_not_open_k": True,
        "elapsed_seconds": round(time.time() - t0, 2),
        "n_seeds": args.n_seeds,
        "n_seq_per_seed": args.n_seq,
        "verdict": overall,
        "levers": levers,
        "lever_verdicts": {k: v["verdict"] for k, v in levers.items()},
        "mechanisms_mean": means,
        "runs": [
            {
                "seed": r["seed"],
                "mechanisms": r["mechanisms"],
                "honesty": r["honesty"],
            }
            for r in runs
        ],
        "honesty": honesty_j,
        "honesty_mean": honesty_mean,
        "whitening_naming_note": white,
        "prior_coding_proxies": PRIOR_CODING_PROXIES,
        "vs_prior_coding": vs_prior,
        "baselines": {
            "static_hebbian_delta_invent_bind": "IMM-46 / docs/delta-rule-binding-verdict.md",
            "hebbian_online": "hebbian_online_static / hebbian_online_dynamic",
        },
        "pre_registered_gates": {
            "lever1": {k: {"op": op, "thr": thr} for k, (op, thr) in LEVER1_GATES.items()},
            "lever2": {k: {"op": op, "thr": thr} for k, (op, thr) in LEVER2_GATES.items()},
            "lever3": {k: {"op": op, "thr": thr} for k, (op, thr) in LEVER3_GATES.items()},
            "honesty": {k: {"op": op, "thr": thr} for k, (op, thr) in HONESTY_GATES.items()},
        },
        "cross_ref": {
            "delta_rule_binding": "docs/delta-rule-binding-verdict.md",
            "formula": "S_t = S_{t-1}(I - β_t k_t k_t^T) + β_t v_t k_t^T",
        },
        "summary": {
            "verdict": overall,
            "lever1": lever1["verdict"],
            "lever2": lever2["verdict"],
            "lever3": lever3["verdict"],
            "honesty": honesty_j["verdict"],
            "best_state": best["state_tracking"],
            "best_nest": best["nest_depth"],
            "best_bracket": best["bracket_valid"],
            "best_polarity_householder": best_hh["polarity"],
            "static_beta01_polarity": means["seq_delta_static_beta01"]["polarity"],
            "static_beta02_polarity": means["seq_delta_static_beta02"]["polarity"],
            "static_beta01_state": means["seq_delta_static_beta01"]["state_tracking"],
            "static_beta01_nest": means["seq_delta_static_beta01"]["nest_depth"],
            "hebb_dyn_state": means["hebbian_online_dynamic"]["state_tracking"],
            "held_without": honesty_mean["held_without_observe_bind"],
            "coords_only": honesty_mean["coords_only_orthography"],
        },
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(json.dumps({"verdict": overall, "summary": payload["summary"]}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
