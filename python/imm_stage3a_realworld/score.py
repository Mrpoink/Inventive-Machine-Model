"""Eval metrics, IMM geometry probes, Gate C, and error taxonomy for Stage 3a."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from imm_stage3a_realworld.dataset import (
    ACTION_CREATE,
    ACTION_DESTROY,
    ACTION_MOVE,
    N_STATE,
    STATE_ABSENT,
    STATE_MOD_FRAG,
    STATE_NON_ENTITY,
    STATE_PRESENT,
    STATE_UNKNOWN,
)
__all__ = [
    "auroc",
    "error_taxonomy",
    "gate_c_birth",
    "geometry_probes",
    "macro_f1",
    "nll_from_logits",
    "ridge_accuracy",
    "score_predictions",
    "slice_mask",
]


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    exp = np.exp(z)
    return exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-12)


def nll_from_logits(logits: np.ndarray, labels: np.ndarray) -> float:
    probs = _softmax(logits)
    labels = np.asarray(labels, dtype=np.int64)
    rows = np.arange(labels.shape[0])
    p = np.clip(probs[rows, labels], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def accuracy(pred: np.ndarray, labels: np.ndarray) -> float:
    if labels.size == 0:
        return float("nan")
    return float(np.mean(np.asarray(pred) == np.asarray(labels)))


def macro_f1(pred: np.ndarray, labels: np.ndarray, n_class: int) -> float:
    pred = np.asarray(pred, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    f1s = []
    for c in range(int(n_class)):
        tp = int(np.sum((pred == c) & (labels == c)))
        fp = int(np.sum((pred == c) & (labels != c)))
        fn = int(np.sum((pred != c) & (labels == c)))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(0.0 if (prec + rec) == 0 else 2.0 * prec * rec / (prec + rec))
    return float(np.mean(f1s)) if f1s else float("nan")


def ridge_accuracy(
    features: np.ndarray,
    labels: np.ndarray,
    fit_mask: np.ndarray,
    eval_mask: np.ndarray,
    n_class: int,
    lam: float = 1e-2,
) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    x_fit = np.asarray(features[fit_mask], dtype=np.float64)
    y_fit = labels[fit_mask]
    x_eval = np.asarray(features[eval_mask], dtype=np.float64)
    y_eval = labels[eval_mask]
    if x_fit.size == 0 or x_eval.size == 0:
        return float("nan")

    def design(x: np.ndarray) -> np.ndarray:
        return np.concatenate([x, np.ones((x.shape[0], 1), dtype=np.float64)], axis=1)

    eye = np.eye(n_class, dtype=np.float64)
    # Drop classes absent from fit with a safe remap.
    present = sorted(set(int(y) for y in y_fit.tolist()))
    if not present:
        return float("nan")
    remap = {c: i for i, c in enumerate(present)}
    y_fit_m = np.asarray([remap[int(y)] for y in y_fit], dtype=np.int64)
    target = np.eye(len(present), dtype=np.float64)[y_fit_m]
    matrix = design(x_fit)
    gram = matrix.T @ matrix
    penalty = np.eye(gram.shape[0], dtype=np.float64)
    penalty[-1, -1] = 0.0
    beta = np.linalg.solve(gram + float(lam) * penalty, matrix.T @ target)
    pred_idx = np.argmax(design(x_eval) @ beta, axis=1)
    inv = {i: c for c, i in remap.items()}
    pred = np.asarray([inv[int(i)] for i in pred_idx], dtype=np.int64)
    return float(np.mean(pred == y_eval))


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Binary AUROC; labels 1 = positive."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    # Mann–Whitney form.
    correct = 0.0
    for p in pos:
        correct += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return float(correct / (pos.size * neg.size))


def unit_rows(rows: np.ndarray) -> np.ndarray:
    stacked = np.asarray(rows, dtype=np.float64)
    return stacked / np.maximum(np.linalg.norm(stacked, axis=1, keepdims=True), 1e-8)


def r_perp(center: np.ndarray, m_all: np.ndarray) -> float:
    center_u = np.asarray(center, dtype=np.float64).reshape(-1)
    center_u = center_u / max(np.linalg.norm(center_u), 1e-8)
    proj = float(np.sum((m_all @ center_u) ** 2))
    return float(np.sqrt(max(0.0, 1.0 - proj)))


def cos_null(center: np.ndarray, null_row: np.ndarray) -> float:
    a = np.asarray(center, dtype=np.float64).reshape(-1)
    b = np.asarray(null_row, dtype=np.float64).reshape(-1)
    a = a / max(np.linalg.norm(a), 1e-8)
    b = b / max(np.linalg.norm(b), 1e-8)
    return float(np.dot(a, b))


def nearest_cabinet(mu: np.ndarray, m_all: np.ndarray) -> tuple[int, float]:
    mu_u = np.asarray(mu, dtype=np.float64).reshape(-1)
    mu_u = mu_u / max(np.linalg.norm(mu_u), 1e-8)
    sims = m_all @ mu_u
    idx = int(np.argmax(sims))
    return idx, float(sims[idx])


def _is_gold(row: dict[str, Any]) -> bool:
    return not bool(row.get("is_negative") or row.get("is_mod_frag"))


def slice_mask(rows: list[dict[str, Any]], kind: str) -> np.ndarray:
    gold = np.asarray([_is_gold(r) for r in rows], dtype=bool)
    if kind == "overall":
        return gold
    if kind == "seen":
        return gold & np.asarray([r.get("entity_split") == "seen" for r in rows], dtype=bool)
    if kind == "held":
        return gold & np.asarray([r.get("entity_split") == "held" for r in rows], dtype=bool)
    if kind == "single":
        return gold & np.asarray([r.get("entity_cardinality") == "single" for r in rows], dtype=bool)
    if kind == "multi":
        return gold & np.asarray([r.get("entity_cardinality") == "multi" for r in rows], dtype=bool)
    if kind == "active":
        return gold & np.asarray([bool(r.get("active_transition")) for r in rows], dtype=bool)
    raise KeyError(f"unknown slice {kind}")


def _slice_metrics(
    state_logits: np.ndarray,
    state_pred: np.ndarray,
    next_state: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    if not np.any(mask):
        empty = {"next_state_acc": float("nan"), "acc": float("nan"), "macro_f1": float("nan"), "nll": float("nan"), "n": 0}
        return empty
    # Next-state: use state head against next_state labels (matched target).
    acc = accuracy(state_pred[mask], next_state[mask])
    return {
        "next_state_acc": acc,
        "acc": acc,
        "macro_f1": macro_f1(state_pred[mask], next_state[mask], N_STATE),
        "nll": nll_from_logits(state_logits[mask], next_state[mask]),
        "n": int(np.sum(mask)),
    }


def score_predictions(
    rows: list[dict[str, Any]],
    preds: dict[str, np.ndarray],
) -> dict[str, Any]:
    state_logits = preds["state_logits"]
    # Prefer next-state targets when scoring "Next-State Accuracy".
    next_state = preds.get("next_state_target")
    if next_state is None:
        next_state = preds["state_target"]
    # Re-decode pred against next_state for fairness: use argmax of state logits.
    state_pred = np.argmax(state_logits, axis=1).astype(np.int64)
    trans_pred = preds["trans_pred"]
    trans_target = preds["trans_target"]

    slices = ("overall", "seen", "held", "single", "multi", "active")
    out: dict[str, Any] = {"slices": {}, "transition_acc_overall": accuracy(trans_pred, trans_target)}
    for kind in slices:
        mask = slice_mask(rows, kind)
        out["slices"][kind] = _slice_metrics(state_logits, state_pred, next_state, mask)
    return out


def geometry_probes(
    rows: list[dict[str, Any]],
    preds: dict[str, np.ndarray],
    mu_bank: np.ndarray | None,
    held_entities: set[str],
) -> dict[str, Any]:
    """IMM geometry: role-from-μ / state-from-μ ridge, entity-from-σ, inter on held;
    r⊥ / nearest-cabinet AUROC held-entity vs entity-absent.
    """
    mu = unit_rows(preds["mu"])
    sigma = np.asarray(preds["sigma"], dtype=np.float64)
    states = np.asarray([int(r["state"]) for r in rows], dtype=np.int64)
    # Proxy "role" = action_id; entity ids hashed into dense labels for ridge.
    actions = np.asarray([int(r["action_id"]) for r in rows], dtype=np.int64)
    ent_ids: dict[str, int] = {}
    entity_labels = []
    for r in rows:
        if r["entity"] not in ent_ids:
            ent_ids[r["entity"]] = len(ent_ids)
        entity_labels.append(ent_ids[r["entity"]])
    entity_labels = np.asarray(entity_labels, dtype=np.int64)

    n = len(rows)
    fit = np.asarray([r.get("entity_split") == "seen" or r.get("split") == "train" for r in rows], dtype=bool)
    # If all test, use first half as fit.
    if int(fit.sum()) < 8:
        fit = np.zeros(n, dtype=bool)
        fit[: max(n // 2, 1)] = True
    held_mask = np.asarray([r["entity"] in held_entities for r in rows], dtype=bool)
    eval_held = held_mask & ~fit
    if int(eval_held.sum()) == 0:
        eval_held = held_mask
    eval_seen = (~held_mask) & ~fit
    if int(eval_seen.sum()) == 0:
        eval_seen = ~held_mask

    role_from_mu = ridge_accuracy(mu, actions, fit, eval_seen if int(eval_seen.sum()) else ~fit, n_class=4)
    state_from_mu = ridge_accuracy(mu, states, fit, eval_seen if int(eval_seen.sum()) else ~fit, n_class=N_STATE)
    entity_from_sigma = ridge_accuracy(
        sigma,
        entity_labels,
        fit,
        eval_seen if int(eval_seen.sum()) else ~fit,
        n_class=max(int(entity_labels.max()) + 1, 2),
    )
    inter_held = ridge_accuracy(
        mu,
        states,
        fit,
        eval_held if int(eval_held.sum()) else held_mask,
        n_class=N_STATE,
    )

    absent_mask = np.asarray(
        [int(r["state"]) == STATE_ABSENT or r.get("is_negative") or r.get("is_mod_frag") for r in rows],
        dtype=bool,
    )
    held_entity_mask = held_mask & ~absent_mask

    rperp_scores = []
    nearest_scores = []
    labels = []
    if mu_bank is not None and mu_bank.size:
        m_entities = np.asarray(mu_bank[:-1], dtype=np.float64)  # drop null
        m_all = m_entities / np.maximum(np.linalg.norm(m_entities, axis=1, keepdims=True), 1e-8)
        for i in range(n):
            if not (held_entity_mask[i] or absent_mask[i]):
                continue
            rp = r_perp(mu[i], m_all)
            _idx, sim = nearest_cabinet(mu[i], m_all)
            # High residual / low nearest-sim → more "entity-absent-like".
            rperp_scores.append(rp)
            nearest_scores.append(1.0 - sim)
            labels.append(1 if absent_mask[i] else 0)
        auroc_r = auroc(np.asarray(rperp_scores), np.asarray(labels, dtype=np.int64)) if labels else float("nan")
        auroc_nn = auroc(np.asarray(nearest_scores), np.asarray(labels, dtype=np.int64)) if labels else float("nan")
    else:
        auroc_r = float("nan")
        auroc_nn = float("nan")

    return {
        "role_from_mu_ridge": role_from_mu,
        "state_from_mu_ridge": state_from_mu,
        "entity_from_sigma_ridge": entity_from_sigma,
        "inter_held_state_from_mu": inter_held,
        "rperp_auroc_held_vs_absent": auroc_r,
        "nearest_cabinet_auroc_held_vs_absent": auroc_nn,
        "n_held_entity": int(held_entity_mask.sum()),
        "n_absent": int(absent_mask.sum()),
    }


def gate_c_birth(
    rows: list[dict[str, Any]],
    preds: dict[str, np.ndarray],
    mu_bank: np.ndarray,
    *,
    tau_perp: float = 0.35,
    agree_min: float = 0.5,
    null_cos_max: float = 0.5,
) -> dict[str, Any]:
    """Gate C: subspace-residual birth on held entities; FP on spikes / non-entities."""
    mu = unit_rows(preds["mu"])
    null_row = mu_bank[-1]
    m_all = unit_rows(mu_bank[:-1])

    # Group held entities with ≥2 contexts.
    by_ent: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        if row.get("entity_split") == "held" and not row.get("is_negative") and not row.get("is_mod_frag"):
            by_ent[row["entity"]].append(i)

    births = 0
    candidates = 0
    for _ent, idxs in by_ent.items():
        if len(idxs) < 2:
            continue
        candidates += 1
        block = mu[idxs]
        center = block.mean(axis=0)
        center = center / max(np.linalg.norm(center), 1e-8)
        agree = float(np.mean(block @ center))
        rp = r_perp(center, m_all)
        cn = cos_null(center, null_row)
        if rp >= float(tau_perp) and agree >= float(agree_min) and cn <= float(null_cos_max):
            births += 1

    # False positives: NON_ENTITY / MOD_FRAG spikes that pass the same bar.
    fp = 0
    fp_n = 0
    for i, row in enumerate(rows):
        if not (row.get("is_negative") or row.get("is_mod_frag") or int(row["state"]) in (STATE_NON_ENTITY, STATE_MOD_FRAG)):
            continue
        fp_n += 1
        center = mu[i]
        rp = r_perp(center, m_all)
        cn = cos_null(center, null_row)
        if rp >= float(tau_perp) and cn <= float(null_cos_max):
            fp += 1

    return {
        "birth_rate": float(births / candidates) if candidates else float("nan"),
        "n_candidates": int(candidates),
        "n_births": int(births),
        "fp_rate": float(fp / fp_n) if fp_n else float("nan"),
        "n_fp_pool": int(fp_n),
        "n_fp": int(fp),
        "tau_perp": float(tau_perp),
        "agree_min": float(agree_min),
        "null_cos_max": float(null_cos_max),
    }


def error_taxonomy(
    rows: list[dict[str, Any]],
    preds: dict[str, np.ndarray],
    top_k: int = 10,
) -> dict[str, Any]:
    """10 concrete failure sentences with shares over a fixed taxonomy."""
    state_pred = np.argmax(preds["state_logits"], axis=1).astype(np.int64)
    next_state = preds.get("next_state_target", preds["state_target"])
    trans_pred = preds["trans_pred"]
    trans_target = preds["trans_target"]

    buckets = Counter()
    failures: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        if state_pred[i] == next_state[i] and trans_pred[i] == trans_target[i]:
            continue
        kind = _failure_kind(row, int(state_pred[i]), int(next_state[i]), int(trans_pred[i]), int(trans_target[i]))
        buckets[kind] += 1
        failures.append(
            {
                "kind": kind,
                "para_id": row["para_id"],
                "step": int(row["step"]),
                "entity": row["entity"],
                "sentence": row["sentence"],
                "gold_next_state": int(next_state[i]),
                "pred_state": int(state_pred[i]),
                "gold_action": int(trans_target[i]),
                "pred_action": int(trans_pred[i]),
                "entity_split": row.get("entity_split"),
            }
        )

    total = max(sum(buckets.values()), 1)
    shares = {k: float(v) / float(total) for k, v in buckets.most_common()}
    # Prefer diversity across kinds for the concrete list.
    picked: list[dict[str, Any]] = []
    seen_kinds: set[str] = set()
    for fail in failures:
        if fail["kind"] not in seen_kinds:
            picked.append(fail)
            seen_kinds.add(fail["kind"])
        if len(picked) >= int(top_k):
            break
    for fail in failures:
        if len(picked) >= int(top_k):
            break
        if fail in picked:
            continue
        picked.append(fail)

    return {
        "n_failures": int(len(failures)),
        "n_rows": int(len(rows)),
        "shares": shares,
        "examples": picked[: int(top_k)],
    }


def _failure_kind(
    row: dict[str, Any],
    pred_state: int,
    gold_state: int,
    pred_action: int,
    gold_action: int,
) -> str:
    if row.get("entity_split") == "held" and pred_state != gold_state:
        return "held_entity_state_miss"
    if row.get("entity_cardinality") == "multi" and pred_state != gold_state:
        return "multi_entity_state_miss"
    if gold_action in (ACTION_CREATE, ACTION_MOVE, ACTION_DESTROY) and pred_action != gold_action:
        if gold_action == ACTION_CREATE:
            return "missed_create"
        if gold_action == ACTION_DESTROY:
            return "missed_destroy"
        return "missed_move"
    if gold_state == STATE_ABSENT and pred_state == STATE_PRESENT:
        return "false_present"
    if gold_state == STATE_PRESENT and pred_state == STATE_ABSENT:
        return "false_absent"
    if gold_state == STATE_UNKNOWN and pred_state != STATE_UNKNOWN:
        return "unknown_collapse"
    if pred_action != gold_action:
        return "transition_confuse"
    return "state_confuse"


def score_arm(
    rows: list[dict[str, Any]],
    preds: dict[str, np.ndarray],
    *,
    mu_bank: np.ndarray | None = None,
    held_entities: set[str] | None = None,
) -> dict[str, Any]:
    metrics = score_predictions(rows, preds)
    geo = None
    gate = None
    if mu_bank is not None and held_entities is not None:
        geo = geometry_probes(rows, preds, mu_bank, held_entities)
        gate = gate_c_birth(rows, preds, mu_bank)
    tax = error_taxonomy(rows, preds, top_k=10)
    return {
        "metrics": metrics,
        "geometry": geo,
        "gate_c": gate,
        "error_taxonomy": tax,
    }
