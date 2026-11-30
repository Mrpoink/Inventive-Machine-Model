"""Score the H=2 net displacement against the pre-registered gates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from imm_net_law_motion.chooser import fit_linear, softmax
from imm_net_law_motion.features import (
    closed_form_choice,
    collision_mask,
    decode,
    exact_law_mask,
    net_features,
    path_features,
    scalar_features,
    sigma_only_features,
    template_scores,
)
from imm_net_law_motion.gates import GATE_HASH, load_gates
from imm_net_law_motion.metrics import confusion, entropy_bits_rows, mutual_info_bits, prob_margin, wilson_low
from imm_net_law_motion.world import (
    LAW_NAMES,
    apply_law,
    build_world,
    iid_trajectories,
    persistent_trajectories,
)

ELIGIBLE = "net_h2_delta_linear"


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _count(mask: np.ndarray) -> int:
    return int(np.asarray(mask).sum())


def _pack_predictions(y: np.ndarray, pred: np.ndarray, probs: np.ndarray, collision: np.ndarray) -> dict:
    correct = pred == y
    p_true = probs[np.arange(len(y)), y]
    margin = prob_margin(probs)
    entropy = entropy_bits_rows(probs)
    return {
        "correct": _count(correct),
        "n": int(len(y)),
        "collision_correct": _count(correct & collision),
        "collision_n": _count(collision),
        "noncollision_correct": _count(correct & ~collision),
        "noncollision_n": _count(~collision),
        "p_true_sum": float(p_true.sum()),
        "collision_p_true_sum": float(p_true[collision].sum()) if collision.any() else 0.0,
        "noncollision_p_true_sum": float(p_true[~collision].sum()) if (~collision).any() else 0.0,
        "margin_sum": float(margin.sum()),
        "collision_margin_sum": float(margin[collision].sum()) if collision.any() else 0.0,
        "noncollision_margin_sum": float(margin[~collision].sum()) if (~collision).any() else 0.0,
        "entropy_sum": float(entropy.sum()),
        "collision_entropy_sum": float(entropy[collision].sum()) if collision.any() else 0.0,
        "noncollision_entropy_sum": float(entropy[~collision].sum()) if (~collision).any() else 0.0,
        "confusion": confusion(y, pred, len(LAW_NAMES)),
    }


def _fit_score(x_train, y_train, x_held, y_held, collision, opt, n_laws: int) -> tuple[dict, np.ndarray, object]:
    model = fit_linear(x_train, y_train, n_laws, opt)
    pred = model.predict(x_held)
    probs = softmax(model.logits(x_held))
    packed = _pack_predictions(y_held, pred, probs, collision)
    weight = np.abs(model.weight).mean(axis=0)
    packed["mean_abs_weight"] = weight
    return packed, pred, model


def _emit_correct(world, frames, horizon: int, pred: np.ndarray) -> int:
    c_now, s_now, _ = decode(frames[:, horizon], world)
    c_fut, s_fut, _ = decode(frames[:, horizon + 1], world)
    c_hat, s_hat = apply_law(c_now, s_now, pred, world)
    return _count((c_hat == c_fut) & (s_hat == s_fut))


def _horizon_arm(world, gates, horizon: int, opt) -> dict:
    n_laws = int(gates["n_laws"])
    radius = float(gates["sigma_radius"])
    train = persistent_trajectories(world.train_cabinets, world, n_laws, horizon)
    held = persistent_trajectories(world.held_cabinets, world, n_laws, horizon)
    x_train = net_features(train.frames[:, 0], train.frames[:, horizon], world, radius)
    x_held = net_features(held.frames[:, 0], held.frames[:, horizon], world, radius)
    collision = collision_mask(held.cabinets[:, 0], held.slots[:, 0], held.label, world, horizon)
    packed, _, _ = _fit_score(x_train, train.label, x_held, held.label, collision, opt, n_laws)
    packed["horizon"] = horizon
    return packed


def _class_fraction_bounds(labels: np.ndarray, n_laws: int) -> tuple[float, float]:
    counts = np.bincount(labels, minlength=n_laws).astype(np.float64)
    frac = counts / counts.sum()
    return float(frac.min()), float(frac.max())


def run_seed(seed: int, gates: dict, fit_twice: bool) -> dict:
    n_laws = int(gates["n_laws"])
    horizon = int(gates["horizon"])
    radius = float(gates["sigma_radius"])
    opt = gates["fit"]
    world = build_world(seed, gates)
    if np.intersect1d(world.train_cabinets, world.held_cabinets).size:
        overlap = 1
    else:
        overlap = 0

    train = persistent_trajectories(world.train_cabinets, world, n_laws, horizon)
    held = persistent_trajectories(world.held_cabinets, world, n_laws, horizon)
    x_train = net_features(train.frames[:, 0], train.frames[:, horizon], world, radius)
    x_held = net_features(held.frames[:, 0], held.frames[:, horizon], world, radius)
    y_train = train.label
    y_held = held.label
    collision = collision_mask(held.cabinets[:, 0], held.slots[:, 0], y_held, world, horizon)

    c0, s0, _ = decode(held.frames[:, 0], world)
    c_h, s_h, _ = decode(held.frames[:, horizon], world)
    decode_mismatches = _count(c0 != held.cabinets[:, 0]) + _count(s0 != held.slots[:, 0])
    decode_mismatches += _count(c_h != held.cabinets[:, horizon]) + _count(s_h != held.slots[:, horizon])

    eligible, pred, model = _fit_score(x_train, y_train, x_held, y_held, collision, opt, n_laws)
    determinism = None
    if fit_twice:
        again = fit_linear(x_train, y_train, n_laws, opt)
        determinism = bool(
            np.array_equal(model.weight, again.weight) and np.array_equal(model.bias, again.bias)
        )

    pred_hash = hashlib.sha256(pred.astype(np.int64).tobytes()).hexdigest()
    emit = _emit_correct(world, held.frames, horizon, pred)

    single_x_train = np.asarray(train.frames[:, horizon], dtype=np.float64)
    single_x_held = np.asarray(held.frames[:, horizon], dtype=np.float64)
    single, _, _ = _fit_score(single_x_train, y_train, single_x_held, y_held, collision, opt, n_laws)

    hist_train = train.frames[:, : horizon + 1]
    hist_held = held.frames[:, : horizon + 1]
    path_train = path_features(hist_train, world, radius)
    path_held = path_features(hist_held, world, radius)
    path, path_pred, _ = _fit_score(path_train, y_train, path_held, y_held, collision, opt, n_laws)
    path_closed = closed_form_choice(path_held, horizon)
    path_exact = exact_law_mask(path_held, horizon)
    path_tie = path_exact.sum(axis=1) > 1
    path_tie_correct = _count((path_pred == y_held) & path_tie)
    path_closed_correct = _count(path_closed == y_held)
    path_emit = _emit_correct(world, held.frames, horizon, path_pred)

    sigma_only, _, _ = _fit_score(
        sigma_only_features(x_train), y_train, sigma_only_features(x_held), y_held, collision, opt, n_laws
    )
    scalars, _, _ = _fit_score(
        scalar_features(x_train), y_train, scalar_features(x_held), y_held, collision, opt, n_laws
    )

    scores = template_scores(held.frames[:, 0], held.frames[:, horizon], world, radius, horizon)
    template_pred = scores.argmax(axis=1).astype(np.int64)
    template_probs = softmax(scores)
    template = _pack_predictions(y_held, template_pred, template_probs, collision)
    draw_rng = np.random.default_rng([seed, int(gates["rng_offset"]["softmax_draw"])])
    cdf = np.cumsum(template_probs, axis=1)
    draw = (draw_rng.random(len(y_held))[:, None] > cdf).sum(axis=1).astype(np.int64)
    template_draw_correct = _count(draw == y_held)

    iid_rng = np.random.default_rng([seed, int(gates["rng_offset"]["iid_world_laws"])])
    iid = iid_trajectories(world.held_cabinets, world, n_laws, horizon, iid_rng)
    iid_train_rng = np.random.default_rng([seed, int(gates["rng_offset"]["iid_world_laws"]), 1])
    iid_train = iid_trajectories(world.train_cabinets, world, n_laws, horizon, iid_train_rng)
    iid_x_train = net_features(iid_train.frames[:, 0], iid_train.frames[:, horizon], world, radius)
    iid_x_held = net_features(iid.frames[:, 0], iid.frames[:, horizon], world, radius)
    iid_collision = np.zeros(len(iid.label), dtype=bool)
    iid_packed, _, _ = _fit_score(iid_x_train, iid_train.label, iid_x_held, iid.label, iid_collision, opt, n_laws)

    frozen_end = held.frames[:, horizon]
    frozen_x = net_features(frozen_end, frozen_end, world, radius)
    frozen_pred = model.predict(frozen_x)
    frozen_correct = _count(frozen_pred == y_held)

    shuffle_rng = np.random.default_rng([seed, int(gates["rng_offset"]["shuffle_history"])])
    perm = shuffle_rng.permutation(len(y_held))
    shuffled_x = net_features(held.frames[perm, 0], held.frames[:, horizon], world, radius)
    shuffled_pred = model.predict(shuffled_x)
    shuffled_correct = _count(shuffled_pred == y_held)

    n_perm = int(gates["shuffled_labels_control"]["permutations_per_seed"])
    label_acc = []
    for i in range(n_perm):
        perm_rng = np.random.default_rng([seed, int(gates["rng_offset"]["shuffle_labels"]), i])
        y_perm = perm_rng.permutation(y_train)
        shuffled_model = fit_linear(x_train, y_perm, n_laws, opt)
        label_acc.append(float((shuffled_model.predict(x_held) == y_held).mean()))

    future_rng = np.random.default_rng([seed, int(gates["rng_offset"]["future_noise"])])
    future = held.frames.copy()
    future[:, horizon + 1] = future_rng.normal(size=future[:, horizon + 1].shape)
    future_pred = model.predict(net_features(future[:, 0], future[:, horizon], world, radius))
    future_changed = _count(future_pred != pred)

    middle_rng = np.random.default_rng([seed, int(gates["rng_offset"]["middle_noise"])])
    middle = held.frames.copy()
    middle[:, 1:horizon] = middle_rng.normal(size=middle[:, 1:horizon].shape)
    middle_pred = model.predict(net_features(middle[:, 0], middle[:, horizon], world, radius))
    middle_changed = _count(middle_pred != pred)

    address = held.cabinets[:, 0] * int(gates["n_slots"]) + held.slots[:, 0]
    mi = mutual_info_bits(y_held, address)
    mi_rng = np.random.default_rng([seed, int(gates["rng_offset"]["mi_shuffle"])])
    mi_shuffled = mutual_info_bits(mi_rng.permutation(y_held), address)
    mi_gap = float(mi - mi_shuffled)

    train_lo, train_hi = _class_fraction_bounds(y_train, n_laws)
    held_lo, held_hi = _class_fraction_bounds(y_held, n_laws)

    one = persistent_trajectories(world.held_cabinets, world, n_laws, 1)
    one_scores = template_scores(one.frames[:, 0], one.frames[:, 1], world, radius, 1)
    one_template = one_scores.argmax(axis=1).astype(np.int64)
    one_closed = closed_form_choice(path_features(one.frames[:, :2], world, radius), 1)
    h1_match = _count(one_template == one_closed)
    h1_template_correct = _count(one_template == one.label)

    reported_h4 = _horizon_arm(world, gates, 4, opt)
    reported_h8 = _horizon_arm(world, gates, 8, opt)

    return {
        "seed": seed,
        "n": int(len(y_held)),
        "overlap": overlap,
        "decode_mismatches": decode_mismatches,
        "mi_gap": mi_gap,
        "class_fraction_min": min(train_lo, held_lo),
        "class_fraction_max": max(train_hi, held_hi),
        "determinism_match": determinism,
        "future_changed": future_changed,
        "middle_changed": middle_changed,
        "eligible": eligible,
        "pred_hash": pred_hash,
        "emit_correct": emit,
        "single_correct": single["correct"],
        "path_correct": path["correct"],
        "path_tie_n": _count(path_tie),
        "path_tie_correct": path_tie_correct,
        "path_closed_correct": path_closed_correct,
        "path_emit_correct": path_emit,
        "path_confusion": path["confusion"],
        "sigma_only_correct": sigma_only["correct"],
        "sigma_only_confusion": sigma_only["confusion"],
        "scalars_correct": scalars["correct"],
        "scalars_confusion": scalars["confusion"],
        "mi": mi,
        "mi_shuffled": mi_shuffled,
        "template_correct": template["correct"],
        "template_draw_correct": template_draw_correct,
        "template_confusion": template["confusion"],
        "iid_correct": iid_packed["correct"],
        "frozen_correct": frozen_correct,
        "shuffled_start_correct": shuffled_correct,
        "label_shuffle_mean": float(np.mean(label_acc)),
        "label_shuffle_values": label_acc,
        "h1_match": h1_match,
        "h1_n": int(len(one.label)),
        "h1_template_correct": h1_template_correct,
        "h4": reported_h4,
        "h8": reported_h8,
    }


def _sum_field(rows: list[dict], key: str) -> int:
    return int(sum(row[key] for row in rows))


def _rate(correct: int, n: int) -> float | None:
    if n <= 0:
        return None
    return float(correct / n)


def _mean_over(total: float, n: int) -> float | None:
    if n <= 0:
        return None
    return float(total / n)


def judge(rows: list[dict], gates: dict) -> dict:
    survive = gates["survive"]
    void = gates["void_if"]
    z = float(survive["wilson_z"])
    n = _sum_field(rows, "n")
    eligible_correct = sum(row["eligible"]["correct"] for row in rows)
    collision_correct = sum(row["eligible"]["collision_correct"] for row in rows)
    collision_n = sum(row["eligible"]["collision_n"] for row in rows)
    non_correct = sum(row["eligible"]["noncollision_correct"] for row in rows)
    non_n = sum(row["eligible"]["noncollision_n"] for row in rows)
    single_correct = _sum_field(rows, "single_correct")
    path_correct = _sum_field(rows, "path_correct")
    iid_correct = _sum_field(rows, "iid_correct")
    frozen_correct = _sum_field(rows, "frozen_correct")
    shuffled_correct = _sum_field(rows, "shuffled_start_correct")
    p_true = sum(row["eligible"]["p_true_sum"] for row in rows)
    collision_p = sum(row["eligible"]["collision_p_true_sum"] for row in rows)
    non_p = sum(row["eligible"]["noncollision_p_true_sum"] for row in rows)
    margin = sum(row["eligible"]["margin_sum"] for row in rows)
    collision_margin = sum(row["eligible"]["collision_margin_sum"] for row in rows)
    non_margin = sum(row["eligible"]["noncollision_margin_sum"] for row in rows)
    entropy = sum(row["eligible"]["entropy_sum"] for row in rows)
    collision_entropy = sum(row["eligible"]["collision_entropy_sum"] for row in rows)
    non_entropy = sum(row["eligible"]["noncollision_entropy_sum"] for row in rows)
    confusion_total = sum(row["eligible"]["confusion"] for row in rows)
    label_means = [row["label_shuffle_mean"] for row in rows]

    eligible_acc = _rate(eligible_correct, n)
    path_acc = _rate(path_correct, n)
    single_acc = _rate(single_correct, n)
    collision_acc = _rate(collision_correct, collision_n)
    non_acc = _rate(non_correct, non_n)
    wilson = wilson_low(eligible_correct, n, z)
    per_seed = [_rate(row["eligible"]["correct"], row["n"]) for row in rows]
    per_seed_single = [_rate(row["single_correct"], row["n"]) for row in rows]
    per_seed_iid = [_rate(row["iid_correct"], row["n"]) for row in rows]

    voids = []
    if single_acc > void["single_frame_pooled_max"]:
        voids.append("single_frame_pooled")
    if any(acc > void["single_frame_seed_max"] for acc in per_seed_single):
        voids.append("single_frame_seed")
    if _rate(iid_correct, n) > void["iid_world_pooled_max"]:
        voids.append("iid_world_pooled")
    if any(acc > void["iid_world_seed_max"] for acc in per_seed_iid):
        voids.append("iid_world_seed")
    if float(np.mean(label_means)) > void["shuffled_labels_pooled_max"]:
        voids.append("shuffled_labels_pooled")
    if any(acc > void["shuffled_labels_seed_max"] for acc in label_means):
        voids.append("shuffled_labels_seed")
    if _rate(frozen_correct, n) > void["frozen_net_pooled_max"]:
        voids.append("frozen_net")
    if _rate(shuffled_correct, n) > void["shuffled_start_pooled_max"]:
        voids.append("shuffled_start")
    if collision_acc > void["collision_accuracy_pooled_max"]:
        voids.append("collision_accuracy")
    ceiling = float(void["ceiling"]) + float(void["above_ceiling_slack"])
    if eligible_acc > ceiling:
        voids.append("above_ceiling")
    if _sum_field(rows, "future_changed") > void["future_perturbation_changed_predictions_max"]:
        voids.append("future_perturbation")
    if _sum_field(rows, "middle_changed") > void["middle_frame_changed_predictions_max"]:
        voids.append("middle_frame")
    if any(row["class_fraction_min"] < void["class_fraction_min"] for row in rows):
        voids.append("class_fraction_min")
    if any(row["class_fraction_max"] > void["class_fraction_max"] for row in rows):
        voids.append("class_fraction_max")
    if path_acc < void["path_pooled_min"]:
        voids.append("path_below_min")
    if any(row["path_tie_n"] != void["path_ties_per_seed"] for row in rows):
        voids.append("path_tie_count")
    h1_n = _sum_field(rows, "h1_n")
    h1_match = _sum_field(rows, "h1_match")
    h1_gap = 1.0 - _rate(h1_match, h1_n)
    if h1_gap > void["h1_template_vs_closed_form_max_gap"]:
        voids.append("h1_template_gap")
    if _rate(_sum_field(rows, "h1_template_correct"), h1_n) < void["h1_template_min"]:
        voids.append("h1_template")
    if _sum_field(rows, "decode_mismatches") > void["decode_mismatches_max"]:
        voids.append("decode")
    if any(row["mi_gap"] > void["mi_gap_bits_max"] for row in rows):
        voids.append("mi_gap")
    if any(row["overlap"] for row in rows):
        voids.append("cabinet_overlap")
    if any(row["determinism_match"] is False for row in rows):
        voids.append("determinism")

    misses = []
    if any(acc < survive["per_seed_accuracy_min"] for acc in per_seed):
        misses.append("per_seed_accuracy")
    if eligible_acc < survive["pooled_accuracy_min"]:
        misses.append("pooled_accuracy")
    if wilson < survive["pooled_wilson_low_min"]:
        misses.append("wilson_low")
    if non_acc < survive["pooled_noncollision_accuracy_min"]:
        misses.append("noncollision_accuracy")
    if collision_acc > survive["pooled_collision_accuracy_max"]:
        misses.append("collision_accuracy_soft_cap")
    non_p_mean = _mean_over(non_p, non_n)
    collision_p_mean = _mean_over(collision_p, collision_n)
    if non_p_mean < survive["pooled_noncollision_p_true_min"]:
        misses.append("noncollision_p_true")
    if collision_p_mean > survive["pooled_collision_p_true_max"]:
        misses.append("collision_p_true")
    lift = eligible_acc - single_acc
    if lift < survive["pooled_lift_over_single_frame_min"]:
        misses.append("lift_over_single_frame")
    gap = path_acc - eligible_acc
    if gap < survive["path_minus_net_min"]:
        misses.append("path_gap")

    if voids:
        overall = "VOID"
        winner = "NONE"
    elif misses:
        overall = "FAIL"
        winner = "NONE"
    else:
        overall = "SURVIVE"
        winner = ELIGIBLE

    def _recall(table: np.ndarray) -> list[dict]:
        out = []
        for i, name in enumerate(LAW_NAMES):
            total = int(table[i].sum())
            hit = int(table[i, i])
            out.append({"law": name, "correct": hit, "n": total, "recall": _rate(hit, total)})
        return out

    def _arm_rate(key: str) -> dict:
        correct = _sum_field(rows, key)
        return {"correct": correct, "n": n, "accuracy": _rate(correct, n)}

    def _horizon(name: str) -> dict:
        correct = sum(row[name]["correct"] for row in rows)
        collision_hit = sum(row[name]["collision_correct"] for row in rows)
        collision_rows = sum(row[name]["collision_n"] for row in rows)
        non_hit = sum(row[name]["noncollision_correct"] for row in rows)
        non_rows = sum(row[name]["noncollision_n"] for row in rows)
        table = sum(row[name]["confusion"] for row in rows)
        return {
            "correct": correct,
            "n": n,
            "accuracy": _rate(correct, n),
            "collision_accuracy": _rate(collision_hit, collision_rows),
            "noncollision_accuracy": _rate(non_hit, non_rows),
            "per_law": _recall(table),
        }

    return {
        "campaign": gates["campaign"],
        "gate_hash": GATE_HASH,
        "overall": overall,
        "winner": winner,
        "is_general_model": False,
        "query_only_open_k_fixed": False,
        "public_beat_claim": False,
        "net_matches_path": bool(abs(path_acc - eligible_acc) <= 0.02),
        "seeds": [row["seed"] for row in rows],
        "voids": voids,
        "survive_misses": misses,
        "eligible_arm": ELIGIBLE,
        "eligible": {
            "correct": eligible_correct,
            "n": n,
            "accuracy": eligible_acc,
            "wilson_low": wilson,
            "collision_correct": collision_correct,
            "collision_n": collision_n,
            "collision_accuracy": collision_acc,
            "noncollision_correct": non_correct,
            "noncollision_n": non_n,
            "noncollision_accuracy": non_acc,
            "p_true": _mean_over(p_true, n),
            "collision_p_true": collision_p_mean,
            "noncollision_p_true": non_p_mean,
            "prob_margin": _mean_over(margin, n),
            "collision_prob_margin": _mean_over(collision_margin, collision_n),
            "noncollision_prob_margin": _mean_over(non_margin, non_n),
            "entropy_nats": _mean_over(entropy, n),
            "collision_entropy_nats": _mean_over(collision_entropy, collision_n),
            "noncollision_entropy_nats": _mean_over(non_entropy, non_n),
            "per_seed": [
                {
                    "seed": row["seed"],
                    "correct": row["eligible"]["correct"],
                    "n": row["n"],
                    "accuracy": _rate(row["eligible"]["correct"], row["n"]),
                    "pred_hash": row["pred_hash"],
                }
                for row in rows
            ],
            "per_law": _recall(confusion_total),
            "confusion": confusion_total,
            "mean_abs_weight": np.mean([row["eligible"]["mean_abs_weight"] for row in rows], axis=0),
            "emit": _arm_rate("emit_correct"),
        },
        "chance": {
            "single_frame": {
                **_arm_rate("single_correct"),
                "per_seed": per_seed_single,
            },
            "iid_world": {**_arm_rate("iid_correct"), "per_seed": per_seed_iid},
            "label_shuffle_mean": float(np.mean(label_means)),
            "label_shuffle_per_seed": label_means,
            "frozen_net": _arm_rate("frozen_correct"),
            "shuffled_start": _arm_rate("shuffled_start_correct"),
            "lift_over_single_frame": lift,
        },
        "path": {
            **_arm_rate("path_correct"),
            "tie_n": _sum_field(rows, "path_tie_n"),
            "tie_correct": _sum_field(rows, "path_tie_correct"),
            "tie_accuracy": _rate(_sum_field(rows, "path_tie_correct"), _sum_field(rows, "path_tie_n")),
            "closed_form": _arm_rate("path_closed_correct"),
            "emit": _arm_rate("path_emit_correct"),
            "per_law": _recall(sum(row["path_confusion"] for row in rows)),
            "gap_path_minus_net": gap,
        },
        "reported": {
            "template_argmax": {
                **_arm_rate("template_correct"),
                "per_law": _recall(sum(row["template_confusion"] for row in rows)),
            },
            "template_softmax_draw": _arm_rate("template_draw_correct"),
            "sigma_only_linear": {
                **_arm_rate("sigma_only_correct"),
                "per_law": _recall(sum(row["sigma_only_confusion"] for row in rows)),
            },
            "scalars_linear": {
                **_arm_rate("scalars_correct"),
                "per_law": _recall(sum(row["scalars_confusion"] for row in rows)),
            },
            "h4_delta_linear": _horizon("h4"),
            "h8_delta_linear": _horizon("h8"),
        },
        "audit": {
            "h1_template_match_rate": _rate(h1_match, h1_n),
            "h1_template_accuracy": _rate(_sum_field(rows, "h1_template_correct"), h1_n),
            "decode_mismatches": _sum_field(rows, "decode_mismatches"),
            "future_changed": _sum_field(rows, "future_changed"),
            "middle_changed": _sum_field(rows, "middle_changed"),
            "mi_gap_per_seed": [row["mi_gap"] for row in rows],
            "determinism_match": [row["determinism_match"] for row in rows],
        },
    }


def run_campaign(gates: dict, seeds: list[int] | None = None) -> dict:
    scored = [int(s) for s in (seeds if seeds is not None else gates["seeds"])]
    excluded = set(int(s) for s in gates["excluded_seeds"])
    if any(seed in excluded for seed in scored):
        raise RuntimeError("a scored seed is on the excluded list")
    if any(seed == int(gates["debug_seed_excluded"]) for seed in scored):
        raise RuntimeError("debug seed 100 is not a scored seed")
    rows = []
    for seed in scored:
        fit_twice = seed == int(gates["seeds"][0]) or seed == 21
        rows.append(run_seed(seed, gates, fit_twice=fit_twice))
    report = judge(rows, gates)
    report["per_seed_records"] = rows
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Net law-motion experiment")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--debug-seed", type=int, default=None)
    args = parser.parse_args()
    gates = load_gates(check=True)
    if args.debug_seed is not None:
        if args.debug_seed != int(gates["debug_seed_excluded"]):
            raise RuntimeError("debug runs are only seed 100")
        record = run_seed(args.debug_seed, gates, fit_twice=True)
        payload = _jsonable(record)
    else:
        payload = _jsonable(run_campaign(gates))
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.out is None:
        print(text)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        if "overall" in payload:
            print(f"{payload['overall']} winner={payload['winner']} hash={payload['gate_hash']}")
        else:
            correct = payload["eligible"]["correct"]
            n = payload["n"]
            print(f"debug seed {payload['seed']} eligible {correct}/{n}")


if __name__ == "__main__":
    main()
