"""Named address laws and a bank of linear walk maps.

Technique
    Discrete laws step a lattice address ``(c, s)``. They are the laws used
    by hard rebuild (plus-one slot, plus-three, mirror, stay, hypernym via
    a parent cabinet). Separately, a bank of ridge maps ``y ≈ W x`` can be
    scored against in-context demos; the lowest residual map is applied to
    the query. That selector is the IMM-49 law bank.

    Discrete laws are refactored from ``apply_law`` in
    ``python/experiment_contractive_es_emit.py``. The linear selector is
    refactored from ``law_bank_predict`` in
    ``python/mechanism_claim_fixes/half_icl_honest.py``
    (branch ``cursor/mechanism-claim-fixes-7dd3``).

Status
    The named laws are the constrained address table. They are not an open
    emit. On honest held walks the linear law bank scored 0.000: it cannot
    hold maps of walks that were not in the bank. HALF-ICL-IMM-BEAT is VOID.
    Invent/bind and μ birth are not steps of a regression episode.
"""

from __future__ import annotations

import numpy as np

LAWS: tuple[str, ...] = ("plus1", "plus3", "mirror", "synonym_stay", "hypernym_move")
RIDGE = 1e-2


def make_parent(n_cabinets: int) -> np.ndarray:
    """Even cabinet → +1, odd cabinet → −1, clipped to the bank."""
    parent = np.arange(n_cabinets, dtype=np.int64)
    parent[0::2] = np.minimum(parent[0::2] + 1, n_cabinets - 1)
    parent[1::2] = np.maximum(parent[1::2] - 1, 0)
    return parent


def _plus1(c: int, s: int, parent: np.ndarray, n_slots: int) -> tuple[int, int]:
    del parent
    return c, (s + 1) % n_slots


def _plus3(c: int, s: int, parent: np.ndarray, n_slots: int) -> tuple[int, int]:
    del parent
    return c, (s + 3) % n_slots


def _mirror(c: int, s: int, parent: np.ndarray, n_slots: int) -> tuple[int, int]:
    del parent
    return c, (-s) % n_slots


def _stay(c: int, s: int, parent: np.ndarray, n_slots: int) -> tuple[int, int]:
    del parent, n_slots
    return c, s


def _hypernym(c: int, s: int, parent: np.ndarray, n_slots: int) -> tuple[int, int]:
    del n_slots
    return int(parent[c]), s


_LAW_FN = {
    "plus1": _plus1,
    "plus3": _plus3,
    "mirror": _mirror,
    "synonym_stay": _stay,
    "hypernym_move": _hypernym,
}


def apply_law(
    c: int,
    s: int,
    law_name: str,
    parent: np.ndarray,
    n_slots: int,
) -> tuple[int, int]:
    fn = _LAW_FN.get(law_name)
    if fn is None:
        raise ValueError(law_name)
    return fn(int(c), int(s), parent, int(n_slots))


def apply_law_batch(
    c: np.ndarray,
    s: np.ndarray,
    law_name: str,
    parent: np.ndarray,
    n_slots: int,
) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(c, dtype=np.int64)
    s = np.asarray(s, dtype=np.int64)
    flat_c = c.reshape(-1)
    flat_s = s.reshape(-1)
    out_c = np.empty_like(flat_c)
    out_s = np.empty_like(flat_s)
    for i in range(flat_c.shape[0]):
        out_c[i], out_s[i] = apply_law(int(flat_c[i]), int(flat_s[i]), law_name, parent, n_slots)
    return out_c.reshape(c.shape), out_s.reshape(s.shape)


def vote_discrete_law(
    c: np.ndarray,
    s: np.ndarray,
    c_next: np.ndarray,
    s_next: np.ndarray,
    parent: np.ndarray,
    n_slots: int,
) -> str:
    """Pick the named law that explains the most demo address steps.

    Ties keep ``LAWS`` order. This is a count over demos, not a query-only
    guess. Cold query-only ``k`` stays near chance in the published suites;
    mode bits are banned as an open-``k`` claim.
    """
    c = np.asarray(c, dtype=np.int64).reshape(-1)
    s = np.asarray(s, dtype=np.int64).reshape(-1)
    c_next = np.asarray(c_next, dtype=np.int64).reshape(-1)
    s_next = np.asarray(s_next, dtype=np.int64).reshape(-1)
    if not (len(c) == len(s) == len(c_next) == len(s_next)):
        raise ValueError("demo address arrays must share a length")
    best_name = LAWS[0]
    best_hits = -1
    for name in LAWS:
        hits = 0
        for i in range(len(c)):
            pc, ps = apply_law(int(c[i]), int(s[i]), name, parent, n_slots)
            hits += int(pc == int(c_next[i]) and ps == int(s_next[i]))
        if hits > best_hits:
            best_hits = hits
            best_name = name
    return best_name


def fit_ridge_map(x: np.ndarray, y: np.ndarray, ridge: float = RIDGE) -> np.ndarray:
    """Ridge map ``W`` with rows so ``y ≈ x @ W.T``. Shape ``(d_out, d_in)``."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = x.shape[1]
    xtx = x.T @ x + ridge * np.eye(d)
    xty = x.T @ y
    try:
        coeff = np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        coeff = np.linalg.pinv(xtx) @ xty
    return coeff.T


def fit_map_bank(pairs: list[tuple[np.ndarray, np.ndarray]], ridge: float = RIDGE) -> np.ndarray:
    """Stack one ridge map per ``(x, y)`` pair. Shape ``(M, d_out, d_in)``."""
    if not pairs:
        raise ValueError("map bank needs at least one walk")
    return np.stack([fit_ridge_map(x, y, ridge=ridge) for x, y in pairs], axis=0)


def select_map(bank: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    """Index of the bank map with the smallest demo residual. Shape ``(B,)``."""
    fit = np.einsum("mij,bkj->bmki", bank, sx)
    err = ((fit - sy[:, None, :, :]) ** 2).sum(axis=(-1, -2))
    return err.argmin(-1)


def law_bank_predict(bank: np.ndarray, sx: np.ndarray, sy: np.ndarray, qx: np.ndarray) -> np.ndarray:
    """Apply the demo-selected train map to each query. Does not snap to the lattice."""
    best = select_map(bank, sx, sy)
    return np.einsum("bij,bj->bi", bank[best], qx).astype(np.float32)
