"""Fit the choosers on train cabinets, score next-step k on held cabinets, apply the locked gates.

The decision reads x_{t-2}, x_{t-1}, x_t only. x_{t+1} is touched after k_hat is fixed,
to score the rebuilt frame.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from imm_query_two_step_history.chooser import Linear, fit_linear, softmax
from imm_query_two_step_history.encoder import (
    closed_form_choice,
    decode_frames,
    decode_rebuild_next,
    encode_history,
)
from imm_query_two_step_history.gates import gate_hash, load_gates
from imm_query_two_step_history.world import (
    LAW_NAMES,
    Trajectories,
    World,
    build_world,
    exact_tie_mask,
    iid_trajectories,
    persistent_trajectories,
)

INDIANAPOLIS = timezone(timedelta(hours=-5))


def wilson_low(correct: int, n_rows: int, z: float) -> float:
    phat = correct / n_rows
    z2 = z * z
    denom = 1.0 + z2 / n_rows
    center = (phat + z2 / (2.0 * n_rows)) / denom
    half = z * np.sqrt(phat * (1.0 - phat) / n_rows + z2 / (4.0 * n_rows * n_rows)) / denom
    return float(center - half)


def score(k_hat: np.ndarray, k_true: np.ndarray, tie: np.ndarray, margin: np.ndarray | None = None) -> dict:
    hit = k_hat == k_true
    out = {
        "n": int(len(hit)),
        "correct": int(hit.sum()),
        "accuracy": float(hit.mean()),
        "tie_n": int(tie.sum()),
        "tie_correct": int(hit[tie].sum()),
        "nontie_n": int((~tie).sum()),
        "nontie_correct": int(hit[~tie].sum()),
    }
    if margin is not None:
        out["margin_sum"] = float(margin.sum())
    return out


def margins(model: Linear, features: np.ndarray) -> np.ndarray:
    p = np.sort(softmax(model.logits(features)), axis=1)
    return p[:, -1] - p[:, -2]


def views(traj: Trajectories, world: World, radius: float) -> dict[str, np.ndarray]:
    """Chooser inputs, built from traj.history only."""
    h = traj.history
    return {
        "single_frame_linear": h[:, 2].copy(),
        "two_step_factorized_linear": encode_history(h, world, 2, radius),
        "one_step_factorized_linear": encode_history(h, world, 1, radius),
        "two_step_raw_linear": h.reshape(len(h), -1).copy(),
    }


def decide(model: Linear, history: np.ndarray, world: World, radius: float) -> np.ndarray:
    return model.predict(encode_history(history, world, 2, radius))


def shuffled_label_mean(
    f_train: np.ndarray,
    y_train: np.ndarray,
    f_held: np.ndarray,
    y_held: np.ndarray,
    tie: np.ndarray,
    seed: int,
    offset: int,
    n_perms: int,
    opt: dict,
) -> dict:
    """Mean held score over many label permutations. Counts are summed, so pooling stays exact."""
    rows = []
    for i in range(n_perms):
        perm = np.random.default_rng([seed, offset, i]).permutation(len(y_train))
        model = fit_linear(f_train, y_train[perm], 5, opt)
        rows.append(score(model.predict(f_held), y_held, tie))
    accs = np.array([r["accuracy"] for r in rows])
    keys = ("n", "correct", "tie_n", "tie_correct", "nontie_n", "nontie_correct")
    out = {key: int(sum(r[key] for r in rows)) for key in keys}
    out["accuracy"] = out["correct"] / out["n"]
    out["permutations"] = n_perms
    out["single_permutation_sd"] = float(accs.std())
    out["single_permutation_max"] = float(accs.max())
    out["single_permutation_above_035"] = int((accs > 0.35).sum())
    return out


def run_seed(seed: int, gates: dict) -> tuple[dict, dict[str, Linear]]:
    world = build_world(seed, gates)
    n_laws = int(gates["n_laws"])
    radius = float(gates["sigma_radius"])
    opt = gates["fit"]
    off = gates["rng_offset"]

    train = persistent_trajectories(world.train_cabinets, world, n_laws)
    held = persistent_trajectories(world.held_cabinets, world, n_laws)
    tie2 = exact_tie_mask(held, world, 2)
    tie1 = exact_tie_mask(held, world, 1)
    tr_views = views(train, world, radius)
    te_views = views(held, world, radius)

    models: dict[str, Linear] = {}
    arms: dict[str, dict] = {}
    for name in tr_views:
        model = fit_linear(tr_views[name], train.next_law, n_laws, opt)
        models[name] = model
        tie = tie1 if name == "one_step_factorized_linear" else tie2
        arms[name] = score(
            model.predict(te_views[name]), held.next_law, tie, margins(model, te_views[name])
        )
        arms[name]["train_accuracy"] = float((model.predict(tr_views[name]) == train.next_law).mean())

    k_closed = closed_form_choice(te_views["two_step_factorized_linear"], 2)
    arms["two_step_factorized_argmax"] = score(k_closed, held.next_law, tie2)

    eligible = models["two_step_factorized_linear"]
    k_hat = decide(eligible, held.history, world, radius)
    x_next = decode_rebuild_next(held.history, k_hat, world)
    frame_hit = np.linalg.norm(x_next - held.future, axis=1) < 1e-9
    confusion = np.zeros((n_laws, n_laws), dtype=np.int64)
    np.add.at(confusion, (held.next_law, k_hat), 1)

    controls: dict[str, dict] = {}
    shuffle_spec = gates.get("shuffled_labels_control")
    if shuffle_spec is None:
        perm = np.random.default_rng(seed + int(off["shuffle_labels"])).permutation(len(train.next_law))
        shuffled = fit_linear(tr_views["two_step_factorized_linear"], train.next_law[perm], n_laws, opt)
        controls["shuffled_labels"] = score(
            shuffled.predict(te_views["two_step_factorized_linear"]), held.next_law, tie2
        )
    else:
        controls["shuffled_labels"] = shuffled_label_mean(
            tr_views["two_step_factorized_linear"],
            train.next_law,
            te_views["two_step_factorized_linear"],
            held.next_law,
            tie2,
            seed,
            int(off["shuffle_labels"]),
            int(shuffle_spec["permutations_per_seed"]),
            opt,
        )

    iid_rng = np.random.default_rng(seed + int(off["iid_world_laws"]))
    iid_train = iid_trajectories(world.train_cabinets, world, n_laws, iid_rng)
    iid_held = iid_trajectories(world.held_cabinets, world, n_laws, iid_rng)
    iid_model = fit_linear(
        encode_history(iid_train.history, world, 2, radius), iid_train.next_law, n_laws, opt
    )
    controls["iid_world"] = score(
        decide(iid_model, iid_held.history, world, radius),
        iid_held.next_law,
        np.zeros(len(iid_held.next_law), dtype=bool),
    )

    frozen = np.repeat(held.history[:, 2:3], 3, axis=1)
    controls["frozen_history"] = score(decide(eligible, frozen, world, radius), held.next_law, tie2)

    hist_perm = np.random.default_rng(seed + int(off["shuffle_history"])).permutation(len(held.next_law))
    mixed = held.history.copy()
    mixed[:, :2] = held.history[hist_perm, :2]
    controls["shuffled_history"] = score(decide(eligible, mixed, world, radius), held.next_law, tie2)

    noise = np.random.default_rng(seed + int(off["future_noise"])).normal(size=held.future.shape)
    perturbed = Trajectories(
        history=held.history,
        future=held.future + noise,
        cabinets=held.cabinets,
        slots=held.slots,
        past_laws=held.past_laws,
        next_law=held.next_law,
    )
    k_perturbed = decide(eligible, perturbed.history, world, radius)
    controls["future_perturbation_changed"] = int((k_perturbed != k_hat).sum())

    controls["constant_law0"] = score(np.zeros_like(held.next_law), held.next_law, tie2)

    c_dec, s_dec, _ = decode_frames(held.history, world)
    row = {
        "arms": arms,
        "controls": controls,
        "frame_hit": int(frame_hit.sum()),
        "frame_hit_tie": int(frame_hit[tie2].sum()),
        "confusion_true_by_pred": confusion.tolist(),
        "tie_rows_law_slot": sorted(
            {(LAW_NAMES[int(k)], int(s)) for k, s in zip(held.next_law[tie2], held.slots[tie2, 2])}
        ),
        "tie_mask_one_step_equals_two_step": bool(np.array_equal(tie1, tie2)),
        "train_fraction": (np.bincount(train.next_law, minlength=n_laws) / len(train.next_law)).tolist(),
        "test_fraction": (np.bincount(held.next_law, minlength=n_laws) / len(held.next_law)).tolist(),
        "cabinets_disjoint": bool(
            np.intersect1d(np.unique(train.cabinets), np.unique(held.cabinets)).size == 0
        ),
        "held_past_frames_decoded_exact": bool(
            np.array_equal(c_dec, held.cabinets[:, :3]) and np.array_equal(s_dec, held.slots[:, :3])
        ),
        "sigma_norm": float(np.linalg.norm(world.sigma, axis=1).mean()),
        "mu_norm": float(np.linalg.norm(world.mu, axis=1).mean()),
    }
    return row, models


def pool(rows: list[dict]) -> dict:
    keys = ("n", "correct", "tie_n", "tie_correct", "nontie_n", "nontie_correct")
    out = {key: int(sum(r[key] for r in rows)) for key in keys}
    out["accuracy"] = out["correct"] / out["n"]
    out["nontie_accuracy"] = out["nontie_correct"] / out["nontie_n"] if out["nontie_n"] else None
    out["tie_accuracy"] = out["tie_correct"] / out["tie_n"] if out["tie_n"] else None
    out["ceiling"] = (out["nontie_n"] + 0.5 * out["tie_n"]) / out["n"]
    if all("margin_sum" in r for r in rows):
        out["mean_margin"] = float(sum(r["margin_sum"] for r in rows)) / out["n"]
    return out


def judge(per_seed: dict, pooled: dict, gates: dict, determinism_ok: bool) -> dict:
    lim = gates["void_if"]
    bar = gates["survive"]
    void: list[str] = []
    elig = pooled["arms"]["two_step_factorized_linear"]
    single = pooled["arms"]["single_frame_linear"]

    def check(value: float, limit: float, label: str) -> None:
        if value > limit:
            void.append(f"{label} {value:.4f} > {limit}")

    check(single["accuracy"], lim["single_frame_pooled_max"], "single-frame pooled")
    check(pooled["controls"]["iid_world"]["accuracy"], lim["iid_world_pooled_max"], "iid-world pooled")
    check(
        pooled["controls"]["shuffled_labels"]["accuracy"],
        lim["shuffled_labels_pooled_max"],
        "shuffled-labels pooled",
    )
    check(
        pooled["controls"]["frozen_history"]["accuracy"],
        lim["frozen_history_pooled_max"],
        "frozen-history pooled",
    )
    check(
        pooled["controls"]["shuffled_history"]["accuracy"],
        lim["shuffled_history_pooled_max"],
        "shuffled-history pooled",
    )
    if elig["tie_accuracy"] is not None:
        check(elig["tie_accuracy"], lim["tie_accuracy_pooled_max"], "eligible tie accuracy")
    check(elig["accuracy"], elig["ceiling"] + lim["above_ceiling_slack"], "eligible above ceiling")
    for seed, row in per_seed.items():
        a = row["arms"]
        c = row["controls"]
        check(a["single_frame_linear"]["accuracy"], lim["single_frame_seed_max"], f"single-frame seed {seed}")
        check(c["iid_world"]["accuracy"], lim["iid_world_seed_max"], f"iid-world seed {seed}")
        check(c["shuffled_labels"]["accuracy"], lim["shuffled_labels_seed_max"], f"shuffled-labels seed {seed}")
        if c["future_perturbation_changed"] > lim["future_perturbation_changed_predictions_max"]:
            void.append(f"future perturbation changed {c['future_perturbation_changed']} picks on seed {seed}")
        for split in ("train_fraction", "test_fraction"):
            for frac in row[split]:
                if not lim["class_fraction_min"] <= frac <= lim["class_fraction_max"]:
                    void.append(f"{split} {frac:.4f} outside band on seed {seed}")
        if not row["cabinets_disjoint"]:
            void.append(f"train and held cabinets overlap on seed {seed}")
    if not determinism_ok:
        void.append("two fits on the first seed did not match bitwise")

    z = float(bar["wilson_z"])
    wl = wilson_low(elig["correct"], elig["n"], z)
    lift = elig["accuracy"] - single["accuracy"]
    lines = {
        "per_seed_accuracy_min": all(
            r["arms"]["two_step_factorized_linear"]["accuracy"] >= bar["per_seed_accuracy_min"]
            for r in per_seed.values()
        ),
        "pooled_accuracy_min": elig["accuracy"] >= bar["pooled_accuracy_min"],
        "pooled_wilson_low_min": wl >= bar["pooled_wilson_low_min"],
        "pooled_nontie_accuracy_min": elig["nontie_accuracy"] >= bar["pooled_nontie_accuracy_min"],
        "pooled_lift_over_single_frame_min": lift >= bar["pooled_lift_over_single_frame_min"],
    }
    if void:
        overall = "VOID"
    elif all(lines.values()):
        overall = "SURVIVE"
    else:
        overall = "FAIL"
    return {
        "overall": overall,
        "void": void,
        "survive_lines": lines,
        "eligible_wilson_low": wl,
        "single_frame_wilson_low": wilson_low(single["correct"], single["n"], z),
        "lift_over_single_frame": lift,
    }


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(gates: dict) -> dict:
    excluded = set(gates.get("excluded_seeds", [])) | {gates["debug_seed_excluded"]}
    if excluded & set(gates["seeds"]):
        raise RuntimeError("an excluded seed cannot be a scored seed")
    per_seed: dict[str, dict] = {}
    first_models: dict[str, Linear] = {}
    first_seed = int(gates["seeds"][0])
    for seed in gates["seeds"]:
        row, models = run_seed(int(seed), gates)
        per_seed[str(seed)] = row
        if int(seed) == first_seed:
            first_models = models
    _, again = run_seed(first_seed, gates)
    determinism_ok = all(
        np.array_equal(first_models[k].weight, again[k].weight)
        and np.array_equal(first_models[k].bias, again[k].bias)
        for k in first_models
    )
    arm_names = list(next(iter(per_seed.values()))["arms"])
    control_names = [
        k for k, v in next(iter(per_seed.values()))["controls"].items() if isinstance(v, dict)
    ]
    pooled = {
        "arms": {a: pool([r["arms"][a] for r in per_seed.values()]) for a in arm_names},
        "controls": {c: pool([r["controls"][c] for r in per_seed.values()]) for c in control_names},
        "frame_hit": sum(r["frame_hit"] for r in per_seed.values()),
        "frame_hit_tie": sum(r["frame_hit_tie"] for r in per_seed.values()),
    }
    verdict = judge(per_seed, pooled, gates, determinism_ok)
    return {
        "campaign": gates["campaign"],
        "gate_hash": gate_hash(gates),
        "code": git_head(),
        "finished": datetime.now(INDIANAPOLIS).strftime("%Y-%m-%d %H:%M America/Indianapolis"),
        "law_names": list(LAW_NAMES),
        "chance": gates["chance"],
        "eligible": gates["eligible"],
        "is_general_model": False,
        "query_only_open_k": False,
        "determinism_ok": determinism_ok,
        "verdict": verdict,
        "pooled": pooled,
        "per_seed": per_seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gates", choices=("run1", "amend1"), default="run1")
    parser.add_argument("--debug-seed", action="store_true", help="run excluded seed 100 only, no verdict")
    args = parser.parse_args()
    if args.debug_seed:
        gates = load_gates(args.gates, check=False)
        row, _ = run_seed(int(gates["debug_seed_excluded"]), gates)
        args.out.write_text(json.dumps({"debug_seed": row}, indent=2, default=list), encoding="utf-8")
        return
    result = run(load_gates(args.gates, check=True))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, default=list), encoding="utf-8")
    print(json.dumps({"overall": result["verdict"]["overall"], "void": result["verdict"]["void"]}, indent=2))
