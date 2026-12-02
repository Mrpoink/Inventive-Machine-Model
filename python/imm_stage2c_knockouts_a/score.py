"""Readouts for Stage-2 birth geometry.

The gated soft mass is the PR #68 law softmax at coefficient 5.3.
Gate C is Subspace-Residual Birth with cross-role / law-surprise coherence on
noun pools. Spikes / subjectless / expletive / single-token use residual+null+
agree only.
"""

from __future__ import annotations

import numpy as np

from imm_nonmultiset_world.probes import SCORE_COEF, law_softmax, oracle_masses
from imm_nonmultiset_world.world import (
    ADJ0,
    FW0,
    HELD_START,
    HELD_TEMPLATES,
    LAWS,
    MAX_LEN,
    MIN_LEN,
    N_ADJ,
    N_SLOTS,
    PAD,
    TRAIN_TEMPLATES,
    apply_law,
    nearest_role,
    pad_batch,
    render,
    render_expletive,
    render_spike,
    render_subjectless_train,
    role_codes,
)

__all__ = [
    "SCORE_COEF",
    "birth_autopsy",
    "cos_null",
    "fixed_grid",
    "group_pools",
    "held_birth_rows",
    "law_softmax",
    "lock_tau_perp",
    "mean_offdiag_cosine",
    "noun_labels_held",
    "oracle_masses",
    "r_perp",
    "residual_energy",
    "ridge_accuracy",
    "single_token_pools",
    "spike_pools",
    "spike_subspace_rate",
    "subjectless_train_rows",
    "expletive_train_rows",
    "subspace_birth",
    "train_center_rows",
    "train_pool_rows",
    "unit_rows",
]


def _ridge_design(x: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(x, dtype=np.float64), np.ones((x.shape[0], 1), dtype=np.float64)], axis=1)


def ridge_beta(features: np.ndarray, labels: np.ndarray, n_class: int, lam: float) -> np.ndarray:
    """Return (n_class, d+1) ridge weights including bias column."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    eye = np.eye(int(n_class), dtype=np.float64)
    target = eye[y]
    matrix = _ridge_design(x)
    gram = matrix.T @ matrix
    penalty = np.eye(gram.shape[0], dtype=np.float64)
    penalty[-1, -1] = 0.0
    return (np.linalg.solve(gram + float(lam) * penalty, matrix.T @ target)).T


def ridge_predict(features: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return np.argmax(_ridge_design(features) @ beta.T, axis=1)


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
    beta = ridge_beta(x_fit, y_fit, n_class, lam)
    pred = ridge_predict(x_eval, beta)
    return float(np.mean(pred == y_eval))


def _clause_rng(noun: int, role: int, template: int, adj_a: int, adj_b: int) -> np.random.Generator:
    return np.random.default_rng([int(noun), int(role), int(template), int(adj_a), int(adj_b), 19])


def fixed_grid(
    nouns: range,
    templates: tuple[int, ...],
    adj_a: int,
    adj_b: int,
    distractor: int,
    regime: str = "fixed_distractor",
) -> list[dict]:
    rows = []
    for noun in nouns:
        for template in templates:
            for role in range(N_SLOTS):
                rng = _clause_rng(int(noun), int(role), int(template), int(adj_a), int(adj_b))
                clause = render(
                    int(noun),
                    int(role),
                    int(template),
                    int(adj_a),
                    int(adj_b),
                    int(distractor),
                    str(regime),
                    rng=rng,
                )
                rows.append(
                    {
                        "noun": int(noun),
                        "template": int(template),
                        "role": int(role),
                        "tokens": clause["tokens"],
                        "subject_index": int(clause["subject_index"]),
                        "length": int(clause["length"]),
                        "adj_a": int(adj_a),
                        "adj_b": int(adj_b),
                        "regime": str(regime),
                    }
                )
    return rows


def held_birth_rows(adj_a: int, adj_b: int, regime: str = "fixed_distractor") -> list[dict]:
    return fixed_grid(range(HELD_START, HELD_START + 8), HELD_TEMPLATES, adj_a, adj_b, 1, regime=regime)


def train_center_rows(regime: str = "fixed_distractor") -> list[dict]:
    return fixed_grid(range(0, 8), (TRAIN_TEMPLATES[0],), 0, 1, 2, regime=regime)


def train_pool_rows(adj_a: int, adj_b: int, regime: str = "fixed_distractor") -> list[dict]:
    return fixed_grid(range(0, 8), (TRAIN_TEMPLATES[1],), adj_a, adj_b, 2, regime=regime)


def subjectless_train_rows() -> list[dict]:
    rows = []
    for row in train_center_rows():
        tokens = render_subjectless_train(
            int(row["template"]),
            int(row["adj_a"]),
            int(row["adj_b"]),
            int(row["role"]),
        )
        rows.append(
            {
                "noun": int(row["noun"]),
                "template": int(row["template"]),
                "role": int(row["role"]),
                "tokens": tokens,
            }
        )
    return rows


def expletive_train_rows() -> list[dict]:
    rows = []
    for row in train_center_rows():
        tokens = render_expletive(
            int(row["template"]),
            int(row["adj_a"]),
            int(row["role"]),
            held_modifiers=False,
        )
        rows.append(
            {
                "noun": int(row["noun"]),
                "template": int(row["template"]),
                "role": int(row["role"]),
                "tokens": tokens,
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
    """Single-token spike: 8 pools of three single-adjective clauses padded with FW."""
    pools = []
    for start in range(0, 8):
        pool = []
        for offset in range(3):
            length = MIN_LEN + ((start + offset) % (MAX_LEN - MIN_LEN + 1))
            tokens = np.full(length, FW0, dtype=np.int64)
            tokens[0] = ADJ0 + int((start * 3 + offset) % N_ADJ)
            for index in range(1, length):
                tokens[index] = FW0 + (index + start) % 8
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
    raw = np.asarray(mu_raw, dtype=np.float64)
    if raw.ndim == 1:
        return np.asarray([float(np.sum(raw * raw))], dtype=np.float64)
    return np.sum(raw * raw, axis=-1)


def r_perp(center: np.ndarray, m_all: np.ndarray) -> float:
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
    train_p = float(np.percentile(np.asarray(train_r, dtype=np.float64), 99))
    subj_p = float(np.percentile(np.asarray(subjectless_r, dtype=np.float64), 99))
    floor = max(train_p, subj_p)
    raw = 0.5 * (floor + 1.0)
    return float(np.clip(raw, float(clip[0]), float(clip[1])))


def _cross_role_agree(mu: np.ndarray, decoded: np.ndarray) -> float:
    mu_u = unit_rows(mu)
    roles = [int(r) for r in decoded]
    distinct = sorted(set(roles))
    if len(distinct) < 2:
        return 0.0
    protos = []
    for role in distinct:
        block = mu_u[np.asarray(roles) == role]
        center = block.mean(axis=0)
        center = center / max(np.linalg.norm(center), 1e-8)
        protos.append(center)
    stacked = np.stack(protos, axis=0)
    return mean_offdiag_cosine(stacked)


def _mean_law_surprise(emissions: np.ndarray, decoded: np.ndarray, coef: float) -> float:
    surprises = []
    for index in range(len(emissions)):
        current = int(decoded[index])
        emission = np.asarray(emissions[index], dtype=np.float64)
        legal = sorted({apply_law(law, current) for law in LAWS})
        masses = [law_softmax(emission, current, nxt, coef) for nxt in legal]
        surprises.append(1.0 - max(masses))
    return float(np.mean(surprises)) if surprises else 1.0


def group_pools(
    rows: list[dict],
    mu: np.ndarray,
    alt: np.ndarray,
    sigma: np.ndarray | None = None,
    emissions: np.ndarray | None = None,
    coef: float = SCORE_COEF,
) -> list[dict]:
    order: dict[tuple[int, int], list[int]] = {}
    for index, row in enumerate(rows):
        order.setdefault((row["noun"], row["template"]), []).append(index)
    pools = []
    mu_u = unit_rows(mu)
    alt_u = unit_rows(alt)
    codes = role_codes()
    for (noun, template), indices in order.items():
        block = mu_u[indices]
        other = alt_u[indices]
        center = block.mean(axis=0)
        center = center / max(np.linalg.norm(center), 1e-8)
        pair = float(np.mean(np.sum(block * other, axis=1)))
        if sigma is not None:
            planes = np.asarray(sigma[indices])[:, :2]
            decoded = np.asarray([nearest_role(planes[i], codes) for i in range(len(indices))], dtype=np.int64)
        else:
            decoded = np.asarray([int(rows[i]["role"]) for i in indices], dtype=np.int64)
        distinct = int(len(set(int(x) for x in decoded)))
        cross_agree = _cross_role_agree(block, decoded)
        if emissions is not None:
            emit = np.asarray(emissions[indices])
            surprise = _mean_law_surprise(emit, decoded, coef)
        else:
            surprise = 1.0
        pools.append(
            {
                "noun": int(noun),
                "template": int(template),
                "k": len(indices),
                "agree": mean_offdiag_cosine(block),
                "adjective": pair,
                "center": center,
                "decoded_roles": decoded,
                "n_distinct_roles": distinct,
                "cross_role_agree": float(cross_agree),
                "law_surprise": float(surprise),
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
    min_distinct_roles: int = 2,
    cross_role_agree_min: float = 0.8,
    law_surprise_max: float = 0.55,
    require_cross_role: bool = True,
) -> dict:
    """Subspace-Residual Birth; noun pools also need cross-role or law-surprise."""
    births = []
    details = []
    for pool in pools:
        center = pool["center"]
        residual = r_perp(center, m_all)
        null_c = cos_null(center, null_row)
        adj_ok = True if not require_adjective else pool["adjective"] >= float(agree_min)
        base = bool(
            pool["k"] >= int(k_min)
            and pool["agree"] >= float(agree_min)
            and adj_ok
            and null_c <= float(null_cos_max)
            and residual > float(tau_perp)
        )
        cross_ok = bool(
            int(pool.get("n_distinct_roles", 0)) >= int(min_distinct_roles)
            and float(pool.get("cross_role_agree", 0.0)) >= float(cross_role_agree_min)
        )
        surprise_ok = bool(float(pool.get("law_surprise", 1.0)) <= float(law_surprise_max))
        coherence_ok = True if not require_cross_role else (cross_ok or surprise_ok)
        born = bool(base and coherence_ok)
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
                "base_ok": base,
                "cross_ok": cross_ok,
                "surprise_ok": surprise_ok,
                "n_distinct_roles": int(pool.get("n_distinct_roles", 0)),
                "cross_role_agree": float(pool.get("cross_role_agree", 0.0)),
                "law_surprise": float(pool.get("law_surprise", 1.0)),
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
    expletive: dict | None = None,
) -> dict:
    span_collapse = 0
    null_capture = 0
    coherence_scatter = 0
    cross_role_fail = 0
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
        if row.get("base_ok") and not row.get("cross_ok") and not row.get("surprise_ok"):
            cross_role_fail += 1
    null_escape = 0
    for residual, null_c in zip(spike.get("r_perp", []), spike.get("cos_null", [])):
        if residual > float(tau_perp) and null_c <= float(null_cos_max):
            null_escape += 1
    for residual, null_c in zip(subjectless.get("r_perp", []), subjectless.get("cos_null", [])):
        if residual > float(tau_perp) and null_c <= float(null_cos_max):
            null_escape += 1
    if expletive is not None:
        for residual, null_c in zip(expletive.get("r_perp", []), expletive.get("cos_null", [])):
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
        "cross_role_fail": int(cross_role_fail),
        "held_r_perp": _stats([row["r_perp"] for row in held_details]),
        "held_cos_null": _stats([row["cos_null"] for row in held_details]),
        "spike_r_perp": _stats(list(spike.get("r_perp", []))),
        "spike_cos_null": _stats(list(spike.get("cos_null", []))),
        "subjectless_r_perp": _stats(list(subjectless.get("r_perp", []))),
        "subjectless_cos_null": _stats(list(subjectless.get("cos_null", []))),
        "expletive_r_perp": _stats(list((expletive or {}).get("r_perp", []))),
        "expletive_cos_null": _stats(list((expletive or {}).get("cos_null", []))),
    }


def noun_labels_held(nouns: np.ndarray) -> np.ndarray:
    return np.asarray(nouns, dtype=np.int64) - HELD_START


def pad_rows(rows: list[dict] | list[np.ndarray]) -> np.ndarray:
    if rows and isinstance(rows[0], dict):
        clauses = [np.asarray(row["tokens"], dtype=np.int64) for row in rows]
    else:
        clauses = [np.asarray(row, dtype=np.int64) for row in rows]
    return pad_batch(clauses, pad=PAD)
