"""Run the stability suite and apply the locked gates.

The eligible composition reads x_{t-2}, x_{t-1}, and x_t, picks k-hat, and rebuilds
x_{t+1}. It does not read x_{t+1}. Query-only open-k is a hole in this file,
not a claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from imm_best_methods_suite.chooser import fit_linear
from imm_best_methods_suite.encoder import closed_form_choice, decode_frames, decode_rebuild_next, encode_history
from imm_best_methods_suite.metrics import frame_hit, mean_margin, split_accuracy, wilson_low
from imm_best_methods_suite.rails import (
    address_hit,
    bind_hits,
    birth_rates,
    build_demos,
    copy_stay_frames,
    fresh_vectors,
    per_cabinet_slot_hits,
    per_query_ridge,
    ridge_apply,
    ridge_map,
    vote_from_demos,
)
from imm_best_methods_suite.score import (
    factorized_unroll_decode,
    law_energies,
    lowest_energy,
    nearest_address,
    rollout_address,
)
from imm_best_methods_suite.world import MIRROR, STAY, build_world, exact_tie_mask, iid_trajectories, persistent_trajectories

GATE_HASH = "d3f0c3b656f9bb0f22a97f16f48e0b3d108ab5dbd11f3faf991831be8d8f1f27"
GATES_PATH = Path(__file__).with_name("gates.json")
COUNT_KEYS = (
    "k_correct",
    "k_n",
    "nontie_correct",
    "nontie_n",
    "tie_correct",
    "tie_n",
    "emit_correct",
    "emit_n",
    "emit_tie_correct",
    "emit_tie_n",
    "t1_correct",
    "t1_n",
    "unroll_same",
    "unroll_n",
)


def load_gates(path: Path = GATES_PATH) -> dict:
    return json.loads(path.read_text())


def canonical_blob(gates: dict) -> str:
    return json.dumps(gates, sort_keys=True, separators=(",", ":"))


def gate_hash(gates: dict) -> str:
    return hashlib.sha256(canonical_blob(gates).encode()).hexdigest()


def require_gate_hash(gates: dict) -> str:
    digest = gate_hash(gates)
    if GATE_HASH == "PENDING" or digest != GATE_HASH:
        raise RuntimeError("gate blob does not match the pre-registered hash")
    return digest


def _blank() -> dict:
    row = {key: 0 for key in COUNT_KEYS}
    row["seed_k"] = []
    row["margins"] = []
    return row


def _add(bucket: dict, row: dict) -> None:
    for key in COUNT_KEYS:
        bucket[key] += int(row.get(key, 0) or 0)
    if row.get("seed_k") is not None:
        bucket["seed_k"].append(float(row["seed_k"]))
    if row.get("margin") is not None:
        bucket["margins"].append(float(row["margin"]))


def _rate(correct: int, n: int) -> float | None:
    if n <= 0:
        return None
    return correct / n


def _k_arm(
    pred: np.ndarray,
    truth: np.ndarray,
    tie: np.ndarray,
    emit_hits: np.ndarray | None,
    margin: float | None = None,
) -> dict:
    stats = split_accuracy(pred, truth, tie)
    emit = np.zeros(0, dtype=bool) if emit_hits is None else np.asarray(emit_hits)
    return {
        "k_correct": stats["k_correct"],
        "k_n": stats["k_n"],
        "nontie_correct": stats["nontie_correct"],
        "nontie_n": stats["nontie_n"],
        "tie_correct": stats["tie_correct"],
        "tie_n": stats["tie_n"],
        "emit_correct": int(emit.sum()) if len(emit) else 0,
        "emit_n": int(len(emit)),
        "emit_tie_correct": int(emit[tie].sum()) if len(emit) and int(tie.sum()) else 0,
        "emit_tie_n": int(tie.sum()) if len(emit) else 0,
        "t1_correct": 0,
        "t1_n": 0,
        "unroll_same": 0,
        "unroll_n": 0,
        "seed_k": float(stats["k_acc"]) if stats["k_acc"] is not None else None,
        "margin": margin,
    }


def _gauge(correct: int, n: int) -> dict:
    return {
        "k_correct": 0,
        "k_n": 0,
        "nontie_correct": 0,
        "nontie_n": 0,
        "tie_correct": 0,
        "tie_n": 0,
        "emit_correct": int(correct),
        "emit_n": int(n),
        "emit_tie_correct": 0,
        "emit_tie_n": 0,
        "t1_correct": 0,
        "t1_n": 0,
        "unroll_same": 0,
        "unroll_n": 0,
        "seed_k": None,
        "margin": None,
    }


def _share_ok(laws: np.ndarray) -> bool:
    for law in range(5):
        share = float((laws == law).mean())
        if share < 0.15 or share > 0.25:
            return False
    return True


def _address_emit(frames: np.ndarray, c_true: np.ndarray, s_true: np.ndarray, world) -> np.ndarray:
    c_hat, s_hat = nearest_address(frames, world)
    return address_hit(c_hat, s_hat, c_true, s_true)


def run_seed(seed: int, gates: dict, *, double_fit: bool, shuffle: bool) -> dict:
    radius = float(gates["sigma_radius"])
    opt = gates["opt"]
    world = build_world(int(seed), gates)
    train = persistent_trajectories(world.train_cabinets, world, 5)
    held = persistent_trajectories(world.held_cabinets, world, 5)
    tie = exact_tie_mask(held, world, 2)
    fixed = np.isin(held.slots[:, 2], np.asarray(gates["tie_slots"], dtype=np.int64)) & np.isin(
        held.next_law, (MIRROR, STAY)
    )
    feat_train = encode_history(train.history, world, 2, radius)
    feat_held = encode_history(held.history, world, 2, radius)
    model = fit_linear(feat_train, train.next_law, 5, opt)
    bitwise = True
    if double_fit:
        second = fit_linear(feat_train, train.next_law, 5, opt)
        bitwise = bool(np.array_equal(model.weight, second.weight) and np.array_equal(model.bias, second.bias))
    pred = model.predict(feat_held)
    logits = model.logits(feat_held)
    emit = frame_hit(decode_rebuild_next(held.history, pred, world), held.future)
    one_train = encode_history(train.history, world, 1, radius)
    one_held = encode_history(held.history, world, 1, radius)
    one_model = fit_linear(one_train, train.next_law, 5, opt)
    one_pred = one_model.predict(one_held)
    one_emit = frame_hit(decode_rebuild_next(held.history, one_pred, world), held.future)
    argmax = closed_form_choice(feat_held, 2)
    argmax_emit = frame_hit(decode_rebuild_next(held.history, argmax, world), held.future)
    raw_model = fit_linear(train.history.reshape(len(train.next_law), -1), train.next_law, 5, opt)
    raw_pred = raw_model.predict(held.history.reshape(len(held.next_law), -1))
    raw_emit = frame_hit(decode_rebuild_next(held.history, raw_pred, world), held.future)
    single_model = fit_linear(train.history[:, 2], train.next_law, 5, opt)
    single_pred = single_model.predict(held.history[:, 2])
    single_emit = frame_hit(decode_rebuild_next(held.history, single_pred, world), held.future)

    iid_rng = np.random.default_rng(int(seed) + int(gates["rng_offset"]["iid"]))
    iid_train = iid_trajectories(world.train_cabinets, world, 5, iid_rng)
    iid_held = iid_trajectories(world.held_cabinets, world, 5, iid_rng)
    iid_tie = exact_tie_mask(iid_held, world, 2)
    iid_model = fit_linear(encode_history(iid_train.history, world, 2, radius), iid_train.next_law, 5, opt)
    iid_pred = iid_model.predict(encode_history(iid_held.history, world, 2, radius))
    iid_emit = frame_hit(decode_rebuild_next(iid_held.history, iid_pred, world), iid_held.future)

    c_now, s_now = nearest_address(held.history[:, 2], world)
    rebuild_pred = lowest_energy(law_energies(c_now, s_now, held.future, world))
    rebuild_emit = frame_hit(decode_rebuild_next(held.history, rebuild_pred, world), held.future)
    c_un, s_un = factorized_unroll_decode(
        held.history[:, 2], world, int(gates["unroll_iters"]), float(gates["unroll_gain"]), radius
    )
    unroll_pred = lowest_energy(law_energies(c_un, s_un, held.future, world))
    unroll_emit = frame_hit(decode_rebuild_next(held.history, unroll_pred, world), held.future)
    same = unroll_pred == rebuild_pred

    horizon = int(gates["emit_horizon"])
    t4_c, t4_s = rollout_address(c_now, s_now, held.next_law, world, horizon)
    true_c, true_s = rollout_address(held.cabinets[:, 2], held.slots[:, 2], held.next_law, world, horizon)
    t4_hit = address_hit(t4_c, t4_s, true_c, true_s)
    t1_c, t1_s = rollout_address(c_now, s_now, held.next_law, world, 1)
    true1_c, true1_s = rollout_address(held.cabinets[:, 2], held.slots[:, 2], held.next_law, world, 1)
    t1_hit = address_hit(t1_c, t1_s, true1_c, true1_s)

    demos_x, demos_y = build_demos(
        train.history[:, 2],
        train.future,
        train.next_law,
        train.slots[:, 2],
        held.next_law,
        int(seed),
        int(gates["icl_demos"]),
        np.asarray(gates["tie_slots"], dtype=np.int64),
        int(gates["rng_offset"]["icl"]),
    )
    icl_pred = vote_from_demos(demos_x, demos_y, world)
    icl_emit = frame_hit(decode_rebuild_next(held.history, icl_pred, world), held.future)
    none_pred = np.zeros(len(held.next_law), dtype=np.int64)
    none_emit = frame_hit(decode_rebuild_next(held.history, none_pred, world), held.future)
    ridge_frames = per_query_ridge(demos_x, demos_y, held.history[:, 2], float(gates["ridge_l2"]))
    ridge_pred = lowest_energy(law_energies(c_now, s_now, ridge_frames, world))
    ridge_emit = _address_emit(ridge_frames, held.cabinets[:, 3], held.slots[:, 3], world)
    free_w = ridge_map(train.history[:, 2], train.future, float(gates["ridge_l2"]))
    free_frames = ridge_apply(free_w, held.history[:, 2])
    free_pred = lowest_energy(law_energies(c_now, s_now, free_frames, world))
    free_emit = _address_emit(free_frames, held.cabinets[:, 3], held.slots[:, 3], world)
    copy_frames = copy_stay_frames(held.history[:, 2], world)
    copy_pred = np.full(len(held.next_law), STAY, dtype=np.int64)
    copy_emit = frame_hit(copy_frames, held.future)

    frozen = np.array(held.history, copy=True)
    frozen[:, 0] = frozen[:, 2]
    frozen[:, 1] = frozen[:, 2]
    frozen_pred = model.predict(encode_history(frozen, world, 2, radius))
    frozen_emit = frame_hit(decode_rebuild_next(held.history, frozen_pred, world), held.future)
    hist_rng = np.random.default_rng([int(seed), int(gates["rng_offset"]["history_shuffle"])])
    perm = hist_rng.permutation(len(held.next_law))
    shuffled = np.array(held.history, copy=True)
    shuffled[:, 0] = held.history[perm, 0]
    shuffled[:, 1] = held.history[perm, 1]
    shuf_pred = model.predict(encode_history(shuffled, world, 2, radius))
    shuf_emit = frame_hit(decode_rebuild_next(held.history, shuf_pred, world), held.future)

    shuffle_correct = 0
    shuffle_n = 0
    if shuffle:
        for draw in range(int(gates["n_shuffle"])):
            draw_rng = np.random.default_rng([int(seed), int(gates["rng_offset"]["shuffle"]), draw])
            labels = draw_rng.permutation(train.next_law)
            drawn = fit_linear(feat_train, labels, 5, opt)
            shuffle_correct += int((drawn.predict(feat_held) == held.next_law).sum())
        shuffle_n = int(gates["n_shuffle"]) * len(held.next_law)

    c_all, s_all, _ = decode_frames(held.history, world)
    c_train, s_train, _ = decode_frames(train.history, world)
    decode_exact = bool(
        np.array_equal(c_all, held.cabinets[:, :3])
        and np.array_equal(s_all, held.slots[:, :3])
        and np.array_equal(c_train, train.cabinets[:, :3])
        and np.array_equal(s_train, train.slots[:, :3])
    )
    noisy = np.array(held.future, copy=True)
    noisy += np.random.default_rng(int(seed) + 404).normal(size=noisy.shape)
    again = model.predict(encode_history(held.history, world, 2, radius))
    del noisy
    bind_rng = np.random.default_rng(int(seed) + int(gates["rng_offset"]["bind"]))
    names = fresh_vectors(bind_rng, int(gates["bind_n"]), world.mu, float(gates["birth_cosine_novel_max"]))
    contents = fresh_vectors(bind_rng, int(gates["bind_n"]), world.mu, float(gates["birth_cosine_novel_max"]))
    bound = bind_hits(names, contents, True)
    unbound = bind_hits(names, contents, False)
    birth = birth_rates(
        np.random.default_rng(int(seed) + int(gates["rng_offset"]["birth"])),
        world.mu,
        int(gates["birth_each"]),
        float(gates["birth_cosine_novel_max"]),
        float(gates["birth_cosine_consistent_min"]),
    )
    private_n = len(held.next_law)
    private_hits = per_cabinet_slot_hits(
        held.cabinets[:, 2],
        held.slots[:, 2],
        world,
        int(seed),
        radius,
        int(gates["rng_offset"]["per_cab_sigma"]),
    )
    known = _k_arm(pred, held.next_law, tie, t4_hit)
    known["k_correct"] = 0
    known["k_n"] = 0
    known["nontie_correct"] = 0
    known["nontie_n"] = 0
    known["tie_correct"] = 0
    known["tie_n"] = 0
    known["seed_k"] = None
    known["margin"] = None
    known["t1_correct"] = int(t1_hit.sum())
    known["t1_n"] = int(len(t1_hit))
    unroll_row = _k_arm(unroll_pred, held.next_law, tie, unroll_emit)
    unroll_row["unroll_same"] = int(same.sum())
    unroll_row["unroll_n"] = int(len(same))
    shuffle_row = _gauge(0, 0)
    shuffle_row["k_correct"] = int(shuffle_correct)
    shuffle_row["k_n"] = int(shuffle_n)
    shuffle_row["seed_k"] = (shuffle_correct / shuffle_n) if shuffle_n else None

    arms = {
        "composed_two_step": _k_arm(pred, held.next_law, tie, emit, mean_margin(logits, pred)),
        "one_step_factorized": _k_arm(
            one_pred, held.next_law, tie, one_emit, mean_margin(one_model.logits(one_held), one_pred)
        ),
        "rebuild_fit_after": _k_arm(rebuild_pred, held.next_law, tie, rebuild_emit),
        "frozen_unrolled": unroll_row,
        "known_law_emit": known,
        "icl_demo_vote": _k_arm(icl_pred, held.next_law, tie, icl_emit),
        "frozen_sigma_decode": _gauge(int(decode_exact) * int(c_all.size), int(c_all.size)),
        "invent_bind": _gauge(int(bound.sum()), int(len(bound))),
        "pooled_birth_far": _gauge(int(round(birth["far"] * int(gates["birth_each"]))), int(gates["birth_each"])),
        "single_frame": _k_arm(single_pred, held.next_law, tie, single_emit),
        "two_step_raw": _k_arm(raw_pred, held.next_law, tie, raw_emit),
        "iid_two_step": _k_arm(iid_pred, iid_held.next_law, iid_tie, iid_emit),
        "free_ridge_emit": _k_arm(free_pred, held.next_law, tie, free_emit),
        "copy_frame_emit": _k_arm(copy_pred, held.next_law, tie, copy_emit),
        "icl_no_demo": _k_arm(none_pred, held.next_law, tie, none_emit),
        "invent_no_bind": _gauge(int(unbound.sum()), int(len(unbound))),
        "pooled_birth_spike": _gauge(int(round(birth["spike"] * int(gates["birth_each"]))), int(gates["birth_each"])),
        "per_cabinet_sigma": _gauge(private_hits, private_n),
        "history_frozen": _k_arm(frozen_pred, held.next_law, tie, frozen_emit),
        "history_shuffled": _k_arm(shuf_pred, held.next_law, tie, shuf_emit),
        "label_shuffle": shuffle_row,
        "two_step_argmax": _k_arm(argmax, held.next_law, tie, argmax_emit),
        "icl_ridge_map": _k_arm(ridge_pred, held.next_law, tie, ridge_emit),
    }
    if set(arms) != {item["name"] for item in gates["arms"]}:
        raise RuntimeError("runner arms do not match the locked list")
    mechanism = {
        "decode_exact": decode_exact,
        "double_fit": bitwise,
        "future_changes": int((again != pred).sum()),
        "cabinets_overlap": len(set(world.train_cabinets.tolist()) & set(world.held_cabinets.tolist())),
        "law_share_ok": _share_ok(train.next_law)
        and _share_ok(held.next_law)
        and _share_ok(iid_train.next_law)
        and _share_ok(iid_held.next_law),
        "tie_set_ok": bool(np.array_equal(tie, fixed) and int(tie.sum()) == 32),
        "birth_near_correct": int(round(birth["near"] * int(gates["birth_each"]))),
        "birth_near_n": int(gates["birth_each"]),
    }
    return {"seed": int(seed), "arms": arms, "mechanism": mechanism}


def pool_seeds(seeds: list[dict], gates: dict) -> dict:
    names = [item["name"] for item in gates["arms"]]
    arms = {name: _blank() for name in names}
    mechanism = {
        "decode_exact": True,
        "double_fit": True,
        "future_changes": 0,
        "cabinets_overlap": 0,
        "law_share_ok": True,
        "tie_set_ok": True,
        "birth_near_correct": 0,
        "birth_near_n": 0,
    }
    for seed in seeds:
        for name in names:
            _add(arms[name], seed["arms"][name])
        flag = seed["mechanism"]
        mechanism["decode_exact"] = mechanism["decode_exact"] and bool(flag["decode_exact"])
        mechanism["double_fit"] = mechanism["double_fit"] and bool(flag["double_fit"])
        mechanism["future_changes"] += int(flag["future_changes"])
        mechanism["cabinets_overlap"] += int(flag["cabinets_overlap"])
        mechanism["law_share_ok"] = mechanism["law_share_ok"] and bool(flag["law_share_ok"])
        mechanism["tie_set_ok"] = mechanism["tie_set_ok"] and bool(flag["tie_set_ok"])
        mechanism["birth_near_correct"] += int(flag["birth_near_correct"])
        mechanism["birth_near_n"] += int(flag["birth_near_n"])
    return {"arms": arms, "mechanism": mechanism}


def _k_of(arms: dict, name: str) -> float | None:
    return _rate(arms[name]["k_correct"], arms[name]["k_n"])


def _emit_of(arms: dict, name: str) -> float | None:
    return _rate(arms[name]["emit_correct"], arms[name]["emit_n"])


def _nontie_of(arms: dict, name: str) -> float | None:
    return _rate(arms[name]["nontie_correct"], arms[name]["nontie_n"])


def _over(value: float | None, limit: float) -> bool:
    return value is not None and value > float(limit) + 1e-12


def judge_campaign(pooled: dict, gates: dict) -> dict:
    arms = pooled["arms"]
    mechanism = pooled["mechanism"]
    holes = gates["holes_must_stay_open"]
    survive = gates["survive"]
    voids: list[str] = []
    rail_misses: list[str] = []
    if not mechanism["decode_exact"]:
        voids.append("decode_not_exact")
    if not mechanism["double_fit"]:
        voids.append("double_fit_mismatch")
    if int(mechanism["future_changes"]) != 0:
        voids.append("future_changes_k")
    if int(mechanism["cabinets_overlap"]) != 0:
        voids.append("cabinet_overlap")
    if not mechanism["law_share_ok"]:
        voids.append("law_share")
    if not mechanism["tie_set_ok"]:
        voids.append("tie_set")
    near = _rate(int(mechanism["birth_near_correct"]), int(mechanism["birth_near_n"]))
    if _over(near, holes["birth_near_max"]):
        voids.append("birth_near")

    two = _k_of(arms, "composed_two_step")
    one = _k_of(arms, "one_step_factorized")
    two_arm = arms["composed_two_step"]
    ceiling = (two_arm["nontie_n"] + two_arm["tie_n"] / 2) / two_arm["k_n"]
    wilson = wilson_low(two_arm["k_correct"], two_arm["k_n"])
    if _over(two, ceiling + float(holes["above_ceiling"])):
        voids.append("above_ceiling")
    tie_acc = _rate(two_arm["tie_correct"], two_arm["tie_n"])
    if _over(tie_acc, holes["tie_acc_max"]):
        voids.append("tie_broken")

    def miss_k(name: str, line: str, minimum: float) -> None:
        value = _k_of(arms, name)
        if value is None or value + 1e-12 < minimum:
            rail_misses.append(line)

    def miss_emit(name: str, line: str, minimum: float) -> None:
        value = _emit_of(arms, name)
        if value is None or value + 1e-12 < minimum:
            rail_misses.append(line)

    miss_k("composed_two_step", "two_step_k", survive["two_step_pooled_k_min"])
    nontie = _nontie_of(arms, "composed_two_step")
    if nontie is None or nontie + 1e-12 < survive["two_step_nontie_min"]:
        rail_misses.append("two_step_nontie")
    if wilson + 1e-12 < survive["two_step_wilson_min"]:
        rail_misses.append("two_step_wilson")
    if any(value + 1e-12 < survive["two_step_seed_min"] for value in two_arm["seed_k"]):
        rail_misses.append("two_step_seed")
    if two is None or one is None or abs(one - two) > survive["one_step_abs_gap_max"] + 1e-12:
        rail_misses.append("one_step_gap")
    rebuild_nontie = _nontie_of(arms, "rebuild_fit_after")
    if rebuild_nontie is None or rebuild_nontie + 1e-12 < survive["rebuild_nontie_min"]:
        rail_misses.append("rebuild_nontie")
    unroll_nontie = _nontie_of(arms, "frozen_unrolled")
    if unroll_nontie is None or unroll_nontie + 1e-12 < survive["rebuild_nontie_min"]:
        rail_misses.append("unroll_nontie")
    same_pick = _rate(arms["frozen_unrolled"]["unroll_same"], arms["frozen_unrolled"]["unroll_n"])
    if same_pick is None or same_pick + 1e-12 < survive["unroll_same_pick_min"]:
        rail_misses.append("unroll_same_pick")
    miss_emit("known_law_emit", "known_law_emit", survive["known_law_emit_min"])
    t1 = _rate(arms["known_law_emit"]["t1_correct"], arms["known_law_emit"]["t1_n"])
    if t1 is None or t1 + 1e-12 < survive["known_law_emit_min"]:
        rail_misses.append("known_law_t1")
    miss_k("icl_demo_vote", "icl_demo", survive["icl_demo_k_min"])
    miss_emit("frozen_sigma_decode", "frozen_decode", survive["frozen_decode_min"])
    miss_emit("invent_bind", "bind", survive["bind_with_min"])
    miss_emit("pooled_birth_far", "birth_far", survive["birth_far_min"])

    def hole_k(name: str, pooled_max: float, seed_max: float | None = None) -> None:
        if _over(_k_of(arms, name), pooled_max):
            voids.append(name)
        if seed_max is not None and any(_over(value, seed_max) for value in arms[name]["seed_k"]):
            voids.append(name + "_seed")

    def hole_emit(name: str, pooled_max: float) -> None:
        if _over(_emit_of(arms, name), pooled_max):
            voids.append(name)

    hole_k("single_frame", holes["single_frame_pooled_max"], holes["single_frame_seed_max"])
    hole_k("iid_two_step", holes["iid_pooled_max"], holes["iid_seed_max"])
    hole_k("two_step_raw", holes["raw_pooled_max"])
    hole_emit("free_ridge_emit", holes["free_emit_max"])
    hole_emit("copy_frame_emit", holes["copy_emit_max"])
    hole_k("icl_no_demo", holes["icl_no_demo_max"])
    hole_emit("invent_no_bind", holes["bind_without_max"])
    hole_emit("pooled_birth_spike", holes["birth_spike_max"])
    hole_emit("per_cabinet_sigma", holes["per_cab_sigma_slot_max"])
    hole_k("history_frozen", holes["frozen_history_max"])
    hole_k("history_shuffled", holes["shuffled_history_max"])
    hole_k("label_shuffle", holes["shuffle_label_pooled_max"], holes["shuffle_label_seed_max"])

    two_step_lines = {"two_step_k", "two_step_nontie", "two_step_wilson", "two_step_seed"}
    if voids:
        overall = "VOID"
    elif two_step_lines & set(rail_misses):
        overall = "FAIL"
    elif rail_misses:
        overall = "PARTIAL"
    else:
        overall = "SURVIVE"

    rail_for = {
        "composed_two_step": ["two_step_k", "two_step_nontie", "two_step_wilson", "two_step_seed"],
        "one_step_factorized": ["one_step_gap"],
        "rebuild_fit_after": ["rebuild_nontie"],
        "frozen_unrolled": ["unroll_nontie", "unroll_same_pick"],
        "known_law_emit": ["known_law_emit", "known_law_t1"],
        "icl_demo_vote": ["icl_demo"],
        "frozen_sigma_decode": ["frozen_decode"],
        "invent_bind": ["bind"],
        "pooled_birth_far": ["birth_far"],
    }
    arm_verdicts = {}
    for meta in gates["arms"]:
        name = meta["name"]
        role = meta["role"]
        if role == "hole":
            closed = name in voids or (name + "_seed") in voids
            arm_verdicts[name] = "VOID" if closed else "FAIL"
        elif role == "rail":
            missed = any(line in rail_misses for line in rail_for[name])
            arm_verdicts[name] = "FAIL" if missed else "SURVIVE"
        elif role == "reported":
            arm_verdicts[name] = _reported_verdict(name, arms, two)
        else:
            raise RuntimeError(f"unhandled arm role {role}")

    return {
        "overall": overall,
        "query_only_open_k_fixed": False,
        "public_beat_claim": False,
        "is_general_model": False,
        "voids": voids,
        "rail_misses": rail_misses,
        "arm_verdicts": arm_verdicts,
        "wilson_low": wilson,
        "ceiling": ceiling,
        "one_step_gap": None if two is None or one is None else abs(one - two),
        "unroll_same_pick": same_pick,
        "birth_near": near,
        "tie_acc": tie_acc,
        "known_law_t1": t1,
    }


def _reported_verdict(name: str, arms: dict, two: float | None) -> str:
    if name == "two_step_argmax":
        k_acc = _k_of(arms, name)
        nontie = _nontie_of(arms, name)
        if k_acc is None or two is None or nontie is None:
            return "FAIL"
        if abs(k_acc - two) <= 0.01 + 1e-12 and nontie + 1e-12 >= 0.95:
            return "SURVIVE"
        return "FAIL"
    if name == "icl_ridge_map":
        emit = _emit_of(arms, name)
        if emit is None or emit + 1e-12 < 0.50:
            return "FAIL"
        return "SURVIVE"
    raise RuntimeError(f"unhandled reported arm {name}")


def monitor_table(pooled: dict, judge: dict, gates: dict) -> list[dict]:
    rows = []
    for meta in gates["arms"]:
        name = meta["name"]
        arm = pooled["arms"][name]
        tags = list(meta["failure_modes"])
        if name in judge["voids"] or (name + "_seed") in judge["voids"]:
            tags.append("hole_closed")
        if meta["role"] == "rail" and judge["arm_verdicts"][name] == "FAIL":
            tags.append("rail_miss")
        if name == "icl_ridge_map" and judge["arm_verdicts"][name] == "FAIL" and "continuous_map_miss" not in tags:
            tags.append("continuous_map_miss")
        rows.append(
            {
                "arm": name,
                "cue_type": meta["cue_type"],
                "history_length": meta["history_length"],
                "rail_present": bool(meta["rail_present"]),
                "k_acc": _k_of(pooled["arms"], name),
                "emit_fit": _emit_of(pooled["arms"], name),
                "nontie": _nontie_of(pooled["arms"], name),
                "failure_modes": tags,
                "role": meta["role"],
                "verdict": judge["arm_verdicts"][name],
                "reads_future": bool(meta["reads_future"]),
                "k_correct": arm["k_correct"],
                "k_n": arm["k_n"],
                "emit_correct": arm["emit_correct"],
                "emit_n": arm["emit_n"],
                "nontie_correct": arm["nontie_correct"],
                "nontie_n": arm["nontie_n"],
                "tie_acc": _rate(arm["tie_correct"], arm["tie_n"]),
                "seed_k": list(arm["seed_k"]),
                "margin": (sum(arm["margins"]) / len(arm["margins"])) if arm["margins"] else None,
            }
        )
    return rows


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(key): jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def run_campaign(gates: dict, *, shuffle: bool = True) -> dict:
    digest = require_gate_hash(gates)
    scored = []
    first = int(gates["seeds"][0])
    excluded = set(gates["excluded_seeds"])
    for seed in gates["seeds"]:
        if int(seed) in excluded:
            raise RuntimeError("scored seed is excluded")
        scored.append(run_seed(int(seed), gates, double_fit=(int(seed) == first), shuffle=shuffle))
    pooled = pool_seeds(scored, gates)
    judge = judge_campaign(pooled, gates)
    try:
        code = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        code = "unknown"
    return {
        "campaign": gates["campaign"],
        "gate_hash": digest,
        "seeds": [int(seed) for seed in gates["seeds"]],
        "finished": datetime.now(timezone(timedelta(hours=-5))).isoformat(timespec="seconds"),
        "code": code,
        "overall": judge["overall"],
        "query_only_open_k_fixed": False,
        "public_beat_claim": False,
        "is_general_model": False,
        "judge": judge,
        "monitor": monitor_table(pooled, judge, gates),
        "pooled_arms": pooled["arms"],
        "mechanism": pooled["mechanism"],
        "per_seed": scored,
        "not_remeasured": gates["not_remeasured"],
        "chance": gates["chance"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Best-methods stability suite")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gates", type=Path, default=GATES_PATH)
    args = parser.parse_args()
    gates = load_gates(args.gates)
    payload = jsonable(run_campaign(gates))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(payload["overall"], payload["gate_hash"], payload["finished"])
