"""Readouts for stage 1e-birth.

The gated soft mass is the PR #68 law softmax at coefficient 5.3, unchanged.
Gate C is Subspace-Residual Birth: a pool births when it sits outside the
train+null span farther than a train-locked τ_⊥, agrees internally, and stays
away from the Null Sink μ_∅. Legacy energy instruments are stored beside the
gates and are not gates.
"""

from __future__ import annotations

import numpy as np

from imm_encoder_bridge_stage1e_birth.world import (
    ADJ0,
    FW0,
    HELD_START,
    HELD_TEMPLATES,
    LAWS,
    N_ADJ,
    N_SLOTS,
    SUBJECT,
    TRAIN_TEMPLATES,
    apply_law,
    render,
    render_spike,
    role_codes,
)

SCORE_COEF = 5.3


def continuous_slot(plane: np.ndarray) -> float:
    coords = np.asarray(plane, dtype=np.float64).reshape(-1)
    angle = float(np.arctan2(coords[1], coords[0]))
    return (angle * N_SLOTS / (2.0 * np.pi)) % float(N_SLOTS)


def law_softmax(emission: np.ndarray, current: int, true_next: int, coef: float) -> float:
    """Mass on the true next role under the four law hypotheses."""
    slot = continuous_slot(emission)
    scores = np.empty(len(LAWS), dtype=np.float64)
    nexts = []
    for index, law in enumerate(LAWS):
        nxt = apply_law(law, int(current))
        delta = (slot - float(nxt) + (N_SLOTS / 2)) % N_SLOTS - (N_SLOTS / 2)
        scores[index] = -float(coef) * delta * delta
        nexts.append(nxt)
    scores = scores - np.max(scores)
    weights = np.exp(scores)
    weights = weights / np.sum(weights)
    return float(sum(weights[i] for i in range(len(LAWS)) if nexts[i] == int(true_next)))


def oracle_masses(coef: float) -> dict[str, float]:
    codes = role_codes()[:, :2]
    masses = []
    for slot in range(N_SLOTS):
        for law in LAWS:
            nxt = apply_law(law, slot)
            masses.append(law_softmax(codes[nxt], slot, nxt, coef))
    values = np.asarray(masses, dtype=np.float64)
    return {"min": float(values.min()), "mean": float(values.mean()), "max": float(values.max())}


def ridge_accuracy(
    features: np.ndarray,
    labels: np.ndarray,
    fit_mask: np.ndarray,
    eval_mask: np.ndarray,
    n_class: int,
    lam: float,
) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    x_fit = np.asarray(features[fit_mask], dtype=np.float64)
    y_fit = labels[fit_mask]
    x_eval = np.asarray(features[eval_mask], dtype=np.float64)
    y_eval = labels[eval_mask]

    def design(x: np.ndarray) -> np.ndarray:
        return np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float64)], axis=1)

    eye = np.eye(n_class, dtype=np.float64)
    target = eye[y_fit]
    matrix = design(x_fit)
    gram = matrix.T @ matrix
    penalty = np.eye(gram.shape[0], dtype=np.float64)
    penalty[-1, -1] = 0.0
    beta = np.linalg.solve(gram + float(lam) * penalty, matrix.T @ target)
    pred = np.argmax(design(x_eval) @ beta, axis=1)
    return float(np.mean(pred == y_eval))


def fixed_grid(
    nouns: range,
    templates: tuple[int, ...],
    adj_a: int,
    adj_b: int,
    distractor: int,
) -> list[dict]:
    rows = []
    for noun in nouns:
        for template in templates:
            for role in range(N_SLOTS):
                rows.append(
                    {
                        "noun": int(noun),
                        "template": int(template),
                        "role": int(role),
                        "tokens": render(int(noun), role, int(template), adj_a, adj_b, distractor),
                    }
                )
    return rows


def held_birth_rows(adj_a: int, adj_b: int) -> list[dict]:
    return fixed_grid(range(HELD_START, HELD_START + 8), HELD_TEMPLATES, adj_a, adj_b, 1)


def train_center_rows() -> list[dict]:
    return fixed_grid(range(0, 8), (TRAIN_TEMPLATES[0],), 0, 1, 2)


def train_pool_rows(adj_a: int, adj_b: int) -> list[dict]:
    return fixed_grid(range(0, 8), (TRAIN_TEMPLATES[1],), adj_a, adj_b, 2)


def blank_subject(tokens: np.ndarray) -> np.ndarray:
    """Replace the subject slot with a function word. Marker and frame stay."""
    out = np.asarray(tokens, dtype=np.int64).copy()
    out[SUBJECT] = FW0
    return out


def subjectless_train_rows() -> list[dict]:
    """Train-cloud clauses with the subject blanked. Gate C negatives."""
    rows = []
    for row in train_center_rows():
        rows.append(
            {
                "noun": int(row["noun"]),
                "template": int(row["template"]),
                "role": int(row["role"]),
                "tokens": blank_subject(row["tokens"]),
            }
        )
    return rows


def spike_pools() -> list[list[np.ndarray]]:
    """Three different adjectives, no subject and no marker. 24 pools."""
    pools = []
    for shift in range(3):
        for start in range(0, N_ADJ, 3):
            pools.append([render_spike(shift % 4, start + offset, shift) for offset in range(3)])
    return pools


def single_token_pools() -> list[list[np.ndarray]]:
    """Single-token spike controls: one adjective token padded with FW0. 24 pools of 3."""
    pools = []
    for start in range(0, N_ADJ, 3):
        pool = []
        for offset in range(3):
            tokens = np.full(18, FW0, dtype=np.int64)
            tokens[0] = ADJ0 + int(start + offset)
            pool.append(tokens)
        pools.append(pool)
    return pools


def mean_offdiag_cosine(rows: np.ndarray) -> float:
    stacked = np.asarray(rows, dtype=np.float64)
    stacked = stacked / np.maximum(np.linalg.norm(stacked, axis=1, keepdims=True), 1e-8)
    if len(stacked) < 2:
        return 1.0
    gram = stacked @ stacked.T
    mask = ~np.eye(len(stacked), dtype=bool)
    return float(gram[mask].mean())


def unit_rows(rows: np.ndarray) -> np.ndarray:
    stacked = np.asarray(rows, dtype=np.float64)
    return stacked / np.maximum(np.linalg.norm(stacked, axis=1, keepdims=True), 1e-8)


def residual_energy(mu_raw: np.ndarray) -> np.ndarray:
    """True ‖μ_raw‖² per row. Not the mean of coordinates."""
    raw = np.asarray(mu_raw, dtype=np.float64)
    if raw.ndim == 1:
        return np.asarray([float(np.sum(raw * raw))], dtype=np.float64)
    return np.sum(raw * raw, axis=-1)


def r_perp(center: np.ndarray, m_all: np.ndarray) -> float:
    """Orthogonal residual energy of a unit center outside the seen+null span."""
    center_u = np.asarray(center, dtype=np.float64).reshape(-1)
    center_u = center_u / max(np.linalg.norm(center_u), 1e-8)
    proj = float(np.sum((m_all @ center_u) ** 2))
    return float(np.sqrt(max(0.0, 1.0 - proj)))


def cos_null(center: np.ndarray, null_row: np.ndarray) -> float:
    center_u = np.asarray(center, dtype=np.float64).reshape(-1)
    null_u = np.asarray(null_row, dtype=np.float64).reshape(-1)
    center_u = center_u / max(np.linalg.norm(center_u), 1e-8)
    null_u = null_u / max(np.linalg.norm(null_u), 1e-8)
    return float(np.dot(center_u, null_u))


def lock_tau_perp(
    train_r: np.ndarray,
    subjectless_r: np.ndarray,
    clip: tuple[float, float],
) -> float:
    """Midpoint between max(99th-pct train, 99th-pct subjectless) and 1.0, clipped."""
    train_p = float(np.percentile(np.asarray(train_r, dtype=np.float64), 99))
    subj_p = float(np.percentile(np.asarray(subjectless_r, dtype=np.float64), 99))
    floor = max(train_p, subj_p)
    raw = 0.5 * (floor + 1.0)
    return float(np.clip(raw, float(clip[0]), float(clip[1])))


def group_pools(rows: list[dict], mu: np.ndarray, alt: np.ndarray) -> list[dict]:
    order: dict[tuple[int, int], list[int]] = {}
    for index, row in enumerate(rows):
        order.setdefault((row["noun"], row["template"]), []).append(index)
    pools = []
    mu_u = unit_rows(mu)
    alt_u = unit_rows(alt)
    for (noun, template), indices in order.items():
        block = mu_u[indices]
        other = alt_u[indices]
        center = block.mean(axis=0)
        center = center / max(np.linalg.norm(center), 1e-8)
        pair = float(np.mean(np.sum(block * other, axis=1)))
        pools.append(
            {
                "noun": int(noun),
                "template": int(template),
                "k": len(indices),
                "agree": mean_offdiag_cosine(block),
                "adjective": pair,
                "center": center,
            }
        )
    return pools


def subspace_birth(
    pools: list[dict],
    m_all: np.ndarray,
    null_row: np.ndarray,
    tau_perp: float,
    agree_min: float,
    k_min: int,
    null_cos_max: float,
    *,
    require_adjective: bool,
) -> dict:
    """Subspace-Residual Birth under the preregistered Gate C rule."""
    births = []
    details = []
    for pool in pools:
        center = pool["center"]
        residual = r_perp(center, m_all)
        null_c = cos_null(center, null_row)
        adj_ok = True if not require_adjective else pool["adjective"] >= float(agree_min)
        born = bool(
            pool["k"] >= int(k_min)
            and pool["agree"] >= float(agree_min)
            and adj_ok
            and null_c <= float(null_cos_max)
            and residual > float(tau_perp)
        )
        births.append(float(born))
        details.append(
            {
                "noun": pool.get("noun"),
                "template": pool.get("template"),
                "born": born,
                "r_perp": residual,
                "cos_null": null_c,
                "agree": float(pool["agree"]),
                "adjective": float(pool.get("adjective", float("nan"))),
                "k": int(pool["k"]),
            }
        )
    return {
        "rate": float(np.mean(births)) if births else float("nan"),
        "n": len(births),
        "details": details,
    }


def spike_subspace_rate(
    mu_pools: np.ndarray,
    m_all: np.ndarray,
    null_row: np.ndarray,
    tau_perp: float,
    agree_min: float,
    null_cos_max: float,
) -> dict:
    births = []
    residuals = []
    nulls = []
    agrees = []
    for index in range(len(mu_pools)):
        block = unit_rows(mu_pools[index])
        center = block.mean(axis=0)
        center = center / max(np.linalg.norm(center), 1e-8)
        residual = r_perp(center, m_all)
        null_c = cos_null(center, null_row)
        agree = mean_offdiag_cosine(block)
        born = bool(
            len(block) >= 3
            and agree >= float(agree_min)
            and null_c <= float(null_cos_max)
            and residual > float(tau_perp)
        )
        births.append(float(born))
        residuals.append(residual)
        nulls.append(null_c)
        agrees.append(agree)
    return {
        "rate": float(np.mean(births)) if births else float("nan"),
        "n": len(births),
        "r_perp": residuals,
        "cos_null": nulls,
        "agree": agrees,
    }


def birth_autopsy(
    held_details: list[dict],
    spike: dict,
    subjectless: dict,
    tau_perp: float,
    null_cos_max: float,
    agree_min: float,
) -> dict:
    """Decomposed failure counts for Gate C. Logged for every arm and seed."""
    span_collapse = 0
    null_capture = 0
    coherence_scatter = 0
    for row in held_details:
        if row["born"]:
            continue
        if row["r_perp"] <= float(tau_perp):
            span_collapse += 1
        if row["cos_null"] > float(null_cos_max):
            null_capture += 1
        if row["agree"] < float(agree_min) or (
            not np.isnan(row["adjective"]) and row["adjective"] < float(agree_min)
        ):
            coherence_scatter += 1
    null_escape = 0
    for residual, null_c in zip(spike.get("r_perp", []), spike.get("cos_null", [])):
        if residual > float(tau_perp) and null_c <= float(null_cos_max):
            null_escape += 1
    for residual, null_c in zip(subjectless.get("r_perp", []), subjectless.get("cos_null", [])):
        if residual > float(tau_perp) and null_c <= float(null_cos_max):
            null_escape += 1

    def _stats(values: list[float]) -> dict:
        arr = np.asarray(values, dtype=np.float64)
        if arr.size == 0:
            return {"mean": float("nan"), "iqr": float("nan")}
        q75, q25 = np.percentile(arr, [75, 25])
        return {"mean": float(arr.mean()), "iqr": float(q75 - q25)}

    return {
        "span_collapse": int(span_collapse),
        "null_sink_capture": int(null_capture),
        "coherence_scatter": int(coherence_scatter),
        "null_sink_escape": int(null_escape),
        "held_r_perp": _stats([row["r_perp"] for row in held_details]),
        "held_cos_null": _stats([row["cos_null"] for row in held_details]),
        "spike_r_perp": _stats(list(spike.get("r_perp", []))),
        "spike_cos_null": _stats(list(spike.get("cos_null", []))),
        "subjectless_r_perp": _stats(list(subjectless.get("r_perp", []))),
        "subjectless_cos_null": _stats(list(subjectless.get("cos_null", []))),
    }


def noun_labels_held(nouns: np.ndarray) -> np.ndarray:
    return np.asarray(nouns, dtype=np.int64) - HELD_START
