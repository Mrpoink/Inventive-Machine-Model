"""Unsnapped (h, S), copied in form from the dual-stream map.

S is a 2x2 Sherman-Morrison map from the current slot plane to the next one.
h is a one-step cabinet write. With the four slot laws the cabinet does not
move, so h keeps a seen bit and a zero cabinet step. This module does not
replace x and does not read a law index.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LAM = 1e-6
BETA = 1.0


@dataclass
class MapState:
    sm: np.ndarray
    precision: np.ndarray
    hidden: np.ndarray

    @property
    def seen(self) -> bool:
        return bool(self.hidden[1, 0] > 0.5)


def empty_map() -> MapState:
    return MapState(
        sm=np.zeros((2, 2), dtype=np.float64),
        precision=np.eye(2, dtype=np.float64) / LAM,
        hidden=np.zeros((2, 1), dtype=np.float64),
    )


def sm_rls_update(
    sm: np.ndarray,
    precision: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pk = precision @ key
    denom = 1.0 + float(key @ pk)
    gain = pk / denom
    error = value - sm @ key
    sm = sm + np.outer(error, gain)
    precision = precision - np.outer(pk, pk) / denom
    return sm, precision


def seq_delta(hidden: np.ndarray, key: np.ndarray, value: np.ndarray, beta: float) -> np.ndarray:
    gram = np.outer(key, key)
    eye = np.eye(key.shape[0], dtype=np.float64)
    return hidden @ (eye - beta * gram) + beta * np.outer(value, key)


def write_map(state: MapState, key: np.ndarray, value: np.ndarray, cabinet_delta: float) -> MapState:
    sm, precision = sm_rls_update(state.sm, state.precision, key, value)
    hidden = seq_delta(
        state.hidden,
        np.array([1.0], dtype=np.float64),
        np.array([float(cabinet_delta), 1.0], dtype=np.float64),
        BETA,
    )
    return MapState(sm=sm, precision=precision, hidden=hidden)


def thought_features(state: MapState, coords: np.ndarray) -> np.ndarray:
    """Ten numbers. No law index.

    S row-major, 1/(1+diag P), the cabinet write, and S times the current plane.
    """
    sm = np.ascontiguousarray(state.sm, dtype=np.float64).reshape(4)
    prec = 1.0 / (1.0 + np.diag(state.precision))
    hidden = np.ascontiguousarray(state.hidden, dtype=np.float64).reshape(2)
    predicted = state.sm @ coords
    return np.concatenate([sm, prec, hidden, predicted]).astype(np.float64)
