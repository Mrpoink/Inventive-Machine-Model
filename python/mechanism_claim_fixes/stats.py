"""Binomial intervals and paired tests on per-item outcomes."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.stats import binomtest

from statsutil import paired_ttest


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def rate(ok: Sequence[bool] | np.ndarray) -> dict:
    ok = np.asarray(ok, dtype=bool)
    k, n = int(ok.sum()), int(ok.size)
    lo, hi = wilson(k, n)
    return {"p": k / n if n else float("nan"), "k": k, "n": n, "ci95": [lo, hi]}


def mcnemar(a: Sequence[bool] | np.ndarray, b: Sequence[bool] | np.ndarray) -> dict:
    """Exact two-sided McNemar test on paired correctness (a vs b on the same items)."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("paired outcomes must align")
    only_a = int((a & ~b).sum())
    only_b = int((~a & b).sum())
    p = 1.0 if only_a + only_b == 0 else float(binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue)
    return {"only_a": only_a, "only_b": only_b, "diff": float(a.mean() - b.mean()), "p": p, "n": int(a.size)}


def paired(a: Sequence[float], b: Sequence[float]) -> dict:
    r = paired_ttest(list(map(float, a)), list(map(float, b)))
    return {"mean_diff": r["mean_diff"], "p": r["p_value"], "n": r["n"], "t": r["t"]}


def mean_ci(xs: Sequence[float]) -> dict:
    xs = np.asarray(xs, dtype=np.float64)
    if xs.size < 2:
        return {"mean": float(xs.mean()) if xs.size else float("nan"), "ci95": [float("nan"), float("nan")], "n": int(xs.size)}
    m = float(xs.mean())
    h = 1.96 * float(xs.std(ddof=1)) / math.sqrt(xs.size)
    return {"mean": m, "ci95": [m - h, m + h], "n": int(xs.size)}
