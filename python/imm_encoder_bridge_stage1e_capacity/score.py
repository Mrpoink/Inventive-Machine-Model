"""Readouts for stage 1d.

The gated soft mass is the PR #68 law softmax at coefficient 5.3, unchanged
from stage 1b. Gate C uses a tau_dist clip on the train-cloud gap, true
‖μ_raw‖² energy, and subjectless train negatives. Legacy instruments are
stored beside the gates and are not gates.
"""

from __future__ import annotations

import numpy as np

from imm_encoder_bridge_stage1e_capacity.world import (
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


def cloud_centers(mu: np.ndarray, nouns: np.ndarray) -> np.ndarray:
    mu_u = unit_rows(mu)
    centers = []
    for noun in range(8):
        block = mu_u[nouns == noun]
        center = block.mean(axis=0)
        centers.append(center / max(np.linalg.norm(center), 1e-8))
    return np.stack(centers)


def mean_pairwise_cosine_distance(centers: np.ndarray) -> float:
    gram = centers @ centers.T
    index = np.triu_indices(len(centers), 1)
    return float(np.mean(1.0 - gram[index]))


def clip_tau_dist(cloud_gap: float, lo: float, hi: float) -> float:
    """Far-birth cutoff. Clipped into [lo, hi] so neither tiny R nor ~1 gaps decide alone."""
    return float(np.clip(float(cloud_gap), float(lo), float(hi)))


def residual_energy(mu_raw: np.ndarray) -> np.ndarray:
    """True ‖μ_raw‖² per row. Not the mean of coordinates."""
    raw = np.asarray(mu_raw, dtype=np.float64)
    if raw.ndim == 1:
        return np.asarray([float(np.sum(raw * raw))], dtype=np.float64)
    return np.sum(raw * raw, axis=-1)


def train_energy_floor(mu_raw: np.ndarray) -> float:
    """Mean pre-norm residual energy ‖μ_raw‖² on the train cloud grid."""
    return float(np.mean(residual_energy(mu_raw)))


def pool_far(center: np.ndarray, clouds: np.ndarray, gap: float) -> bool:
    distances = 1.0 - clouds @ center
    return bool(float(np.min(distances)) > gap)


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


def birth_rate(pools: list[dict], clouds: np.ndarray, gap: float, agree_min: float, k_min: int) -> dict:
    births = []
    for pool in pools:
        far = pool_far(pool["center"], clouds, gap)
        born = bool(
            pool["k"] >= int(k_min)
            and pool["agree"] >= float(agree_min)
            and pool["adjective"] >= float(agree_min)
            and far
        )
        births.append(float(born))
    return {"rate": float(np.mean(births)) if births else float("nan"), "n": len(births)}


def legacy_far_birth(mu: np.ndarray, nouns: np.ndarray, templates: np.ndarray, cabinets: np.ndarray) -> float:
    """Stage-1 rule, reported beside the new one."""
    groups: dict[tuple[int, int], list[np.ndarray]] = {}
    for index, noun in enumerate(nouns):
        groups.setdefault((int(noun), int(templates[index])), []).append(mu[index])
    births = []
    for vectors in groups.values():
        stacked = unit_rows(np.stack(vectors))
        agree = mean_offdiag_cosine(stacked)
        center = stacked.mean(axis=0)
        center = center / max(np.linalg.norm(center), 1e-8)
        dist = float(np.linalg.norm(cabinets - center.reshape(1, -1), axis=1).min())
        births.append(float(len(stacked) >= 3 and agree >= 0.8 and dist > 0.5))
    return float(np.mean(births)) if births else float("nan")


def energy_spike_rate(
    mu_pools: np.ndarray,
    energy_pools: np.ndarray,
    energy_floor: float,
    agree_min: float,
    energy_ratio_min: float,
) -> dict:
    """Spike births when unit μ agrees and pre-norm energy looks like a noun basin."""
    births = []
    for index in range(len(mu_pools)):
        agree = mean_offdiag_cosine(mu_pools[index])
        energy = float(np.mean(energy_pools[index]))
        born = bool(agree >= float(agree_min) and energy >= float(energy_ratio_min) * float(energy_floor))
        births.append(float(born))
    return {"rate": float(np.mean(births)) if births else float("nan"), "n": len(births)}


def subjectless_negative_rate(
    mu: np.ndarray,
    energy: np.ndarray,
    nouns: np.ndarray,
    energy_floor: float,
    agree_min: float,
    energy_ratio_min: float,
) -> dict:
    """Subjectless train pools. A birth here is a false positive for Gate C."""
    pools = []
    energies = []
    for noun in sorted(set(int(n) for n in nouns)):
        mask = nouns == noun
        pools.append(mu[mask])
        energies.append(energy[mask])
    return energy_spike_rate(
        np.stack([unit_rows(block) for block in pools]),
        np.stack(energies),
        energy_floor,
        agree_min,
        energy_ratio_min,
    )


def noun_labels_held(nouns: np.ndarray) -> np.ndarray:
    return np.asarray(nouns, dtype=np.int64) - HELD_START
