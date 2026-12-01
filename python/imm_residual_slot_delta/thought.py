"""Unsnapped (h, S).

S is a 2×2 Sherman–Morrison map from the current slot coordinate to the next
one. h is a one-step sequence-delta of the cabinet move. Neither object is a
lattice point. This module does not replace x.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from imm_residual_slot_delta.lattice import LAWS, apply_law, slot_and_delta, slot_circle, successor


@dataclass
class MapState:
    sm: np.ndarray
    precision: np.ndarray
    hidden: np.ndarray

    @property
    def cabinet_delta(self) -> float:
        return float(self.hidden[0, 0])

    @property
    def seen(self) -> bool:
        return bool(self.hidden[1, 0] > 0.5)


def empty_map(lam: float) -> MapState:
    return MapState(
        sm=np.zeros((2, 2), dtype=np.float64),
        precision=np.eye(2, dtype=np.float64) / lam,
        hidden=np.zeros((2, 1), dtype=np.float64),
    )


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
    """H <- H (I - β k k^T) + β v k^T."""
    gram = np.outer(key, key)
    eye = np.eye(key.shape[0], dtype=np.float64)
    return hidden @ (eye - beta * gram) + beta * np.outer(value, key)


def write_map(
    state: MapState,
    key: np.ndarray,
    value: np.ndarray,
    cabinet_delta: float,
    beta: float,
) -> MapState:
    """Keep every earlier pair. There is no return to the last pair."""
    sm, precision = sm_rls_update(state.sm, state.precision, key, value)
    hidden = seq_delta(
        state.hidden,
        np.array([1.0], dtype=np.float64),
        np.array([cabinet_delta, 1.0], dtype=np.float64),
        beta,
    )
    return MapState(sm=sm, precision=precision, hidden=hidden)


def thought_features(state: MapState, coords: np.ndarray) -> np.ndarray:
    """Ten numbers. No law index.

    S row-major, a bounded precision diagonal, the cabinet write, and S σ.
    The precision feature is 1 / (1 + diag P), so the 1/λ start does not
    land in the net as 10^6.
    """
    sm = np.ascontiguousarray(state.sm, dtype=np.float64).reshape(4)
    prec = 1.0 / (1.0 + np.diag(state.precision))
    hidden = np.ascontiguousarray(state.hidden, dtype=np.float64).reshape(2)
    predicted = state.sm @ coords
    return np.concatenate([sm, prec, hidden, predicted]).astype(np.float64)


def second_singular(sm: np.ndarray) -> float:
    singular = np.linalg.svd(sm, compute_uv=False)
    if singular.shape[0] < 2:
        return 0.0
    return float(singular[1])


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
    """Softmax over the five laws. An unseen thought is the uniform mixture."""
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
    """Closed-form reader. The angle of S σ is the continuous slot."""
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


def frame_probability(
    law_probs: np.ndarray,
    current: tuple[int, int],
    true_next: tuple[int, int],
    n_slots: int,
    n_cabinets: int,
    held_start: int,
) -> float:
    """Mass on laws whose next address equals the true next lattice point."""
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
    """Lowest-index argmax law, then whether that law's next address matches."""
    choice = int(np.argmax(law_probs))
    cabinet, slot = current
    nxt = apply_law(LAWS[choice], cabinet, slot, n_slots, n_cabinets, held_start)
    return int(nxt == true_next)


def ring_table(gates: dict) -> dict[str, list[float]]:
    """The address-grid rule with no μ draw. Instrument, not a seed."""
    world = gates["world"]
    score = gates["score"]
    n_slots = int(world["n_slots"])
    n_steps = int(world["n_steps"])
    n_cabinets = int(world["n_cabinets"])
    held_start = int(world["held_start"])
    radius = float(world["radius"])
    lam = float(score["rls_lambda"])
    beta = float(score["beta"])
    slot_coef = float(score["slot_coef"])
    cab_coef = float(score["cabinet_coef"])
    coords_bank = slot_circle(n_slots, radius)
    soft = np.zeros(n_steps, dtype=np.float64)
    hard = np.zeros(n_steps, dtype=np.float64)
    memoryless = np.zeros(n_steps, dtype=np.float64)
    rows = 0
    for start_slot in range(n_slots):
        for law in LAWS:
            rows += 1
            state = empty_map(lam)
            cabinet, slot = 0, start_slot
            for step in range(n_steps):
                true_next = apply_law(law, cabinet, slot, n_slots, n_cabinets, held_start)
                coords = coords_bank[slot]
                law_probs = law_probs_from_map(state, coords, slot, n_slots, slot_coef, cab_coef)
                blank = law_probs_from_prediction(0.0, 0.0, slot, n_slots, False, slot_coef, cab_coef)
                current = (cabinet, slot)
                soft[step] += frame_probability(
                    law_probs, current, true_next, n_slots, n_cabinets, held_start
                )
                hard[step] += hard_frame(
                    law_probs, current, true_next, n_slots, n_cabinets, held_start
                )
                memoryless[step] += frame_probability(
                    blank, current, true_next, n_slots, n_cabinets, held_start
                )
                nxt_coords = coords_bank[true_next[1]]
                moves = 1.0 if true_next[0] == successor(cabinet, n_cabinets, held_start) else 0.0
                state = write_map(state, coords, nxt_coords, moves, beta)
                cabinet, slot = true_next
    scale = float(rows)
    return {
        "unsnapped_by_step": (soft / scale).tolist(),
        "unsnapped_hard_by_step": (hard / scale).tolist(),
        "memoryless_by_step": (memoryless / scale).tolist(),
    }
