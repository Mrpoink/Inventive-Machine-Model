"""Minimal stats helpers (no scipy dependency)."""

from __future__ import annotations

import math
from typing import Sequence


def mean(xs: Sequence[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else float("nan")


def variance(xs: Sequence[float], ddof: int = 1) -> float:
    if len(xs) <= ddof:
        return float("nan")
    m = mean(xs)
    return float(sum((x - m) ** 2 for x in xs) / (len(xs) - ddof))


def std(xs: Sequence[float], ddof: int = 1) -> float:
    v = variance(xs, ddof=ddof)
    return float(math.sqrt(v)) if v == v else float("nan")


def t_critical_95(df: int) -> float:
    """Approximate two-sided 95% t critical values for common df."""
    # Selected from t-tables; linear interp for gaps.
    table = {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        6: 2.447,
        7: 2.365,
        8: 2.306,
        9: 2.262,
        10: 2.228,
        12: 2.179,
        15: 2.131,
        20: 2.086,
        30: 2.042,
        60: 2.000,
        120: 1.980,
    }
    if df in table:
        return table[df]
    keys = sorted(table)
    if df < keys[0]:
        return table[keys[0]]
    if df > keys[-1]:
        return 1.96
    for lo, hi in zip(keys, keys[1:]):
        if lo <= df <= hi:
            w = (df - lo) / (hi - lo)
            return table[lo] * (1 - w) + table[hi] * w
    return 1.96


def mean_ci_95(xs: Sequence[float]) -> dict:
    n = len(xs)
    m = mean(xs)
    s = std(xs)
    if n < 2 or s != s:
        return {"mean": m, "std": s, "n": n, "ci95_low": m, "ci95_high": m, "sem": float("nan")}
    sem = s / math.sqrt(n)
    tcrit = t_critical_95(n - 1)
    return {
        "mean": m,
        "std": s,
        "n": n,
        "sem": sem,
        "ci95_low": m - tcrit * sem,
        "ci95_high": m + tcrit * sem,
    }


def student_t_cdf(t: float, df: int) -> float:
    """Approximate P(T <= t) for Student-t via regularized incomplete beta."""
    if df <= 0:
        return float("nan")
    x = df / (df + t * t)
    # Incomplete beta I_x(a,b) with a=df/2, b=1/2
    a = df / 2.0
    b = 0.5
    ib = _regularized_incomplete_beta(x, a, b)
    if t >= 0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Continued-fraction approximation of regularized incomplete beta."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    # Use symmetry when helpful
    if x > (a + 1) / (a + b + 2):
        return 1.0 - _regularized_incomplete_beta(1 - x, b, a)
    ln_front = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1 - x)
    )
    front = math.exp(ln_front) / a
    # Lentz continued fraction
    max_iter = 200
    eps = 1e-10
    am, bm = 1.0, 1.0
    az = 1.0
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    bz = 1.0 - qab * x / qap
    for m in range(1, max_iter + 1):
        em = float(m)
        tem = em + em
        d = em * (b - em) * x / ((qam + tem) * (a + tem))
        ap = az + d * am
        bp = bz + d * bm
        d = -(a + em) * (qab + em) * x / ((a + tem) * (qap + tem))
        app = ap + d * az
        bpp = bp + d * bz
        am, bm, az, bz = ap / bpp, bp / bpp, app / bpp, 1.0
        if abs(az - am) < eps * abs(az):
            return front * az
    return front * az


def paired_ttest(a: Sequence[float], b: Sequence[float]) -> dict:
    """Two-sided paired t-test of a vs b (H0: mean(a-b)=0)."""
    if len(a) != len(b) or len(a) < 2:
        return {
            "n": len(a),
            "mean_diff": float("nan"),
            "t": float("nan"),
            "df": 0,
            "p_value": float("nan"),
            "cohens_d": float("nan"),
            "significant_0_05": False,
        }
    diffs = [x - y for x, y in zip(a, b)]
    md = mean(diffs)
    sd = std(diffs)
    n = len(diffs)
    df = n - 1
    if sd == 0 or sd != sd:
        t = float("inf") if md != 0 else 0.0
        p = 0.0 if md != 0 else 1.0
    else:
        t = md / (sd / math.sqrt(n))
        # two-sided
        cdf = student_t_cdf(abs(t), df)
        p = max(0.0, min(1.0, 2.0 * (1.0 - cdf)))
    # Cohen's d for paired: mean_diff / std(diff)
    d = md / sd if sd and sd == sd and sd != 0 else float("nan")
    return {
        "n": n,
        "mean_diff": md,
        "t": t,
        "df": df,
        "p_value": p,
        "cohens_d": d,
        "significant_0_05": bool(p < 0.05),
    }
