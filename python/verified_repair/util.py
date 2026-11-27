"""Small numeric helpers. No torch."""

from __future__ import annotations

import numpy as np


def as_float(x: float) -> float:
    return float(x)


def unit_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12
    return x / n


def unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x) + 1e-12)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(unit(a), unit(b)))


def mode_mod(values: np.ndarray, modulus: int) -> int:
    counts = np.bincount(np.asarray(values, dtype=np.int64) % modulus, minlength=modulus)
    return int(counts.argmax())


def wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def kabsch(a: np.ndarray, b: np.ndarray, *, reflections: bool) -> np.ndarray:
    """Right-multiply rotation: a @ R ≈ b. a, b are (N, 2)."""
    m = a.T @ b
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    if not reflections and np.linalg.det(r) < 0:
        u = u.copy()
        u[:, -1] *= -1
        r = u @ vt
    return r


def proper_rotation(d: int, rng: np.random.Generator) -> np.ndarray:
    raw = rng.normal(size=(d, d))
    q, r = np.linalg.qr(raw)
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def orthogonal_rows(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    if n > d:
        raise ValueError(f"need n ≤ d to build orthogonal cabinets, got {n}>{d}")
    raw = rng.normal(size=(d, n))
    q, r = np.linalg.qr(raw)
    signs = np.sign(np.diag(r)[:n])
    signs[signs == 0] = 1
    return (q[:, :n] * signs).T.copy()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return (float(center - half), float(center + half))


def mcnemar_p(n10: int, n01: int) -> float:
    """Two-sided McNemar p via chi-square with continuity correction."""
    n = n10 + n01
    if n == 0:
        return 1.0
    stat = (abs(n10 - n01) - 1) ** 2 / n
    return float(min(1.0, np.erfc(np.sqrt(stat / 2.0))))


def micro(bits_by_seed: dict, seeds: tuple[int, ...]) -> dict:
    parts = [np.asarray(bits_by_seed[str(s)], dtype=np.float64) for s in seeds]
    bits = np.concatenate(parts)
    k = int(bits.sum())
    n = int(bits.size)
    lo, hi = wilson(k, n)
    return {"acc": float(bits.mean()) if n else 0.0, "k": k, "n": n, "wilson95": [lo, hi]}


def to_py(obj):
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
