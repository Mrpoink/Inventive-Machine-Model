"""Unsnapped (h, S), its snap, and the distributions those states induce.

S is a 2×2 Sherman–Morrison map from the current slot coordinate to the next
one. h is a sequence-delta write of the cabinet step. Neither object is a
lattice point. The snap arm throws away every pair but the last one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from imm_dual_stream_thought.lattice import LAWS, apply_law, slot_and_delta


@dataclass
class MapState:
    """SM-RLS slot map plus the sequence-delta cabinet write."""

    sm: np.ndarray
    precision: np.ndarray
    hidden: np.ndarray

    @property
    def cabinet_delta(self) -> float:
        return float(self.hidden[0, 0])

    @property
    def seen(self) -> bool:
        return bool(self.hidden[1, 0] > 0.5)


@dataclass
class DeltaState:
    """One-key sequence-delta memory of the last integer slot step."""

    hidden: np.ndarray

    @property
    def slot_delta(self) -> float:
        return float(self.hidden[0, 0])

    @property
    def cabinet_delta(self) -> float:
        return float(self.hidden[1, 0])

    @property
    def seen(self) -> bool:
        return bool(self.hidden[2, 0] > 0.5)


def empty_map(lam: float) -> MapState:
    return MapState(
        sm=np.zeros((2, 2), dtype=np.float64),
        precision=np.eye(2, dtype=np.float64) / lam,
        hidden=np.zeros((2, 1), dtype=np.float64),
    )


def empty_delta() -> DeltaState:
    return DeltaState(hidden=np.zeros((3, 1), dtype=np.float64))


def sm_rls_update(
    sm: np.ndarray,
    precision: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """One Sherman–Morrison least-squares step. key and value are 2-vectors."""
    pk = precision @ key
    denom = 1.0 + float(key @ pk)
    gain = pk / denom
    error = value - sm @ key
    sm = sm + np.outer(error, gain)
    precision = precision - np.outer(pk, pk) / denom
    return sm, precision


def seq_delta(hidden: np.ndarray, key: np.ndarray, value: np.ndarray, beta: float) -> np.ndarray:
    """S <- S (I - β k k^T) + β v k^T. hidden stores S, shaped (value, key)."""
    gram = np.outer(key, key)
    eye = np.eye(key.shape[0], dtype=np.float64)
    return hidden @ (eye - beta * gram) + beta * np.outer(value, key)


def write_map(
    state: MapState,
    key: np.ndarray,
    value: np.ndarray,
    cabinet_delta: float,
    lam: float,
    beta: float,
    snap: bool,
) -> MapState:
    """Teacher-forced write of one observed pair.

    Unsnapped: the 2×2 map keeps every earlier pair.
    Snap: the map is replaced by the rank-1 memory of this pair alone, and the
    precision is reset, so the next step cannot use a second direction.
    h is rewritten from this same pair. With β = 1 and one key, that rewrite
    already forgets older cabinet steps, snap or not.
    """
    sm = state.sm
    precision = state.precision
    if snap and state.seen:
        sm = np.zeros((2, 2), dtype=np.float64)
        precision = np.eye(2, dtype=np.float64) / lam
    sm, precision = sm_rls_update(sm, precision, key, value)
    if snap:
        sm = np.outer(value, key) / float(key @ key)
        precision = np.eye(2, dtype=np.float64) / lam
    hidden = seq_delta(
        state.hidden,
        np.array([1.0], dtype=np.float64),
        np.array([cabinet_delta, 1.0], dtype=np.float64),
        beta,
    )
    return MapState(sm=sm, precision=precision, hidden=hidden)


def write_delta(
    state: DeltaState,
    slot_delta: float,
    cabinet_delta: float,
    beta: float,
) -> DeltaState:
    hidden = seq_delta(
        state.hidden,
        np.array([1.0], dtype=np.float64),
        np.array([slot_delta, cabinet_delta, 1.0], dtype=np.float64),
        beta,
    )
    return DeltaState(hidden=hidden)


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores)
    weights = np.exp(shifted)
    return weights / np.sum(weights)


def law_probs_from_prediction(
    slot_cont: float,
    cabinet_delta: float,
    slot: int,
    n_slots: int,
    seen: bool,
    slot_coef: float,
    cab_coef: float,
) -> np.ndarray:
    """Softmax over the five laws. Unseen state is the uniform mixture."""
    if not seen:
        return np.full(len(LAWS), 1.0 / len(LAWS), dtype=np.float64)
    scores = np.empty(len(LAWS), dtype=np.float64)
    half = n_slots / 2.0
    for index, law in enumerate(LAWS):
        target_slot, moves = slot_and_delta(law, slot, n_slots)
        d_slot = (slot_cont - target_slot + half) % n_slots - half
        d_cab = cabinet_delta - float(moves)
        scores[index] = -slot_coef * d_slot * d_slot - cab_coef * d_cab * d_cab
    return _softmax(scores)


def law_probs_from_map(
    state: MapState,
    coords: np.ndarray,
    slot: int,
    n_slots: int,
    slot_coef: float,
    cab_coef: float,
) -> np.ndarray:
    """P(k | x_t, h_t, S_t) from the angle of S σ and the cabinet write in h."""
    if not state.seen:
        return law_probs_from_prediction(0.0, 0.0, slot, n_slots, False, slot_coef, cab_coef)
    predicted = state.sm @ coords
    angle = float(np.arctan2(predicted[1], predicted[0]))
    if angle < 0.0:
        angle += 2.0 * np.pi
    slot_cont = angle / (2.0 * np.pi) * n_slots
    return law_probs_from_prediction(
        slot_cont,
        state.cabinet_delta,
        slot,
        n_slots,
        True,
        slot_coef,
        cab_coef,
    )


def law_probs_from_delta(
    state: DeltaState,
    slot: int,
    n_slots: int,
    slot_coef: float,
    cab_coef: float,
) -> np.ndarray:
    """Replay the last integer slot step. This does not read S."""
    if not state.seen:
        return law_probs_from_prediction(0.0, 0.0, slot, n_slots, False, slot_coef, cab_coef)
    replay = (slot + state.slot_delta) % n_slots
    return law_probs_from_prediction(
        float(replay),
        state.cabinet_delta,
        slot,
        n_slots,
        True,
        slot_coef,
        cab_coef,
    )


def frame_probability(
    law_probs: np.ndarray,
    current: tuple[int, int],
    true_next: tuple[int, int],
    n_slots: int,
    n_cabinets: int,
    held_start: int,
) -> float:
    """Mass on laws whose rebuild equals the true next lattice point."""
    total = 0.0
    cabinet, slot = current
    for index, law in enumerate(LAWS):
        nxt = apply_law(law, cabinet, slot, n_slots, n_cabinets, held_start)
        if nxt == true_next:
            total += float(law_probs[index])
    return total


def hard_frame(
    law_probs: np.ndarray,
    current: tuple[int, int],
    true_next: tuple[int, int],
    n_slots: int,
    n_cabinets: int,
    held_start: int,
) -> int:
    """Lowest-index argmax law, then that law's rebuilt next point."""
    choice = int(np.argmax(law_probs))
    cabinet, slot = current
    nxt = apply_law(LAWS[choice], cabinet, slot, n_slots, n_cabinets, held_start)
    return int(nxt == true_next)
