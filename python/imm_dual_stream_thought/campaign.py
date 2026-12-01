"""Score the dual-stream arms. Predict, then write. The next frame is not an input."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from imm_dual_stream_thought.lattice import (
    LAWS,
    apply_law,
    build_lattice,
    circ_delta,
    decode,
    encode,
    slot_and_delta,
    slot_circle,
    successor,
)
from imm_dual_stream_thought.recurrence import (
    MapState,
    empty_delta,
    empty_map,
    frame_probability,
    hard_frame,
    law_probs_from_delta,
    law_probs_from_map,
    write_delta,
    write_map,
)

PRIMARY = (1, 2, 3)


@dataclass
class StepObs:
    cabinet: int
    slot: int
    coords: np.ndarray
    x: np.ndarray


def _clone_map(state: MapState) -> MapState:
    return MapState(
        sm=state.sm.copy(),
        precision=state.precision.copy(),
        hidden=state.hidden.copy(),
    )


def _step_matches(
    law: str,
    current: StepObs,
    nxt: StepObs,
    lattice_slots: np.ndarray,
    radius: float,
    tol: float,
    n_slots: int,
    n_cabinets: int,
    held_start: int,
) -> bool:
    """Slot residual in the σ plane, and the cabinet bit, checked apart."""
    target_slot, moves = slot_and_delta(law, current.slot, n_slots)
    if moves:
        slot_residual = float(np.linalg.norm(nxt.coords - current.coords) / radius)
        cabinet_ok = nxt.cabinet == successor(current.cabinet, n_cabinets, held_start)
        slot_ok = nxt.slot == current.slot
    else:
        slot_residual = float(np.linalg.norm(nxt.coords - lattice_slots[target_slot]) / radius)
        cabinet_ok = nxt.cabinet == current.cabinet
        slot_ok = nxt.slot == target_slot
    return slot_residual < tol and cabinet_ok and slot_ok


def history_law_probs(
    observed: list[StepObs],
    lattice_slots: np.ndarray,
    radius: float,
    tol: float,
    n_slots: int,
    n_cabinets: int,
    held_start: int,
) -> tuple[np.ndarray, int]:
    """Uniform over laws whose factorized residuals match every past step."""
    keep: list[int] = []
    for index, law in enumerate(LAWS):
        matched = True
        for older, newer in zip(observed, observed[1:]):
            if not _step_matches(
                law,
                older,
                newer,
                lattice_slots,
                radius,
                tol,
                n_slots,
                n_cabinets,
                held_start,
            ):
                matched = False
                break
        if matched:
            keep.append(index)
    probs = np.zeros(len(LAWS), dtype=np.float64)
    if not keep:
        probs[:] = 1.0 / len(LAWS)
        return probs, 1
    share = 1.0 / len(keep)
    for index in keep:
        probs[index] = share
    return probs, 0


def _predict_map(
    state: MapState,
    current: StepObs,
    x_next_unread: np.ndarray,
    n_slots: int,
    slot_coef: float,
    cab_coef: float,
) -> np.ndarray:
    # Shape only. A value in the next frame must not move this distribution.
    if x_next_unread.shape != current.x.shape:
        raise ValueError("next-frame array has the wrong shape")
    return law_probs_from_map(state, current.coords, current.slot, n_slots, slot_coef, cab_coef)


def _roll_persistent(
    start_c: int,
    start_s: int,
    law: str,
    n_steps: int,
    n_slots: int,
    n_cabinets: int,
    held_start: int,
) -> list[tuple[int, int]]:
    frames = [(start_c, start_s)]
    cabinet, slot = start_c, start_s
    for _ in range(n_steps):
        cabinet, slot = apply_law(law, cabinet, slot, n_slots, n_cabinets, held_start)
        frames.append((cabinet, slot))
    return frames


def _observe(lattice, cabinet: int, slot: int) -> tuple[StepObs, int]:
    x = encode(lattice, cabinet, slot)
    hat_c, hat_s, coords = decode(lattice, x)
    mismatch = int((hat_c, hat_s) != (cabinet, slot))
    return StepObs(cabinet=hat_c, slot=hat_s, coords=coords, x=x), mismatch


def _cabinet_move(current: int, nxt: int, n_cabinets: int, held_start: int) -> float:
    if nxt == successor(current, n_cabinets, held_start):
        return 1.0
    return 0.0


def fit_single_frame(
    features: np.ndarray,
    labels: np.ndarray,
    n_class: int,
    steps: int,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float],
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Full-batch Adam on a linear softmax. Coupled L2. Starts at zero. float64."""
    count, width = features.shape
    weights = np.zeros((width, n_class), dtype=np.float64)
    bias = np.zeros(n_class, dtype=np.float64)
    mom_w = np.zeros_like(weights)
    vel_w = np.zeros_like(weights)
    mom_b = np.zeros_like(bias)
    vel_b = np.zeros_like(bias)
    beta1, beta2 = betas
    for step in range(1, steps + 1):
        logits = features @ weights + bias
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(count), labels] = 1.0
        grad_logits = (probs - one_hot) / count
        grad_w = features.T @ grad_logits + weight_decay * weights
        grad_b = np.sum(grad_logits, axis=0) + weight_decay * bias
        mom_w = beta1 * mom_w + (1.0 - beta1) * grad_w
        vel_w = beta2 * vel_w + (1.0 - beta2) * grad_w * grad_w
        mom_b = beta1 * mom_b + (1.0 - beta1) * grad_b
        vel_b = beta2 * vel_b + (1.0 - beta2) * grad_b * grad_b
        weights -= learning_rate * (mom_w / (1.0 - beta1**step)) / (
            np.sqrt(vel_w / (1.0 - beta2**step)) + epsilon
        )
        bias -= learning_rate * (mom_b / (1.0 - beta1**step)) / (
            np.sqrt(vel_b / (1.0 - beta2**step)) + epsilon
        )
    return weights, bias


def linear_law_probs(features: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
    logits = features @ weights + bias
    logits -= np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def plug_in_mi(laws: np.ndarray, addresses: np.ndarray) -> float:
    """Plug-in mutual information, in bits."""
    count = len(laws)
    joint = Counter(zip(laws.tolist(), addresses.tolist()))
    law_counts = Counter(laws.tolist())
    address_counts = Counter(addresses.tolist())
    info = 0.0
    for (law, address), hits in joint.items():
        prob = hits / count
        info += prob * math.log(
            prob / ((law_counts[law] / count) * (address_counts[address] / count)),
            2,
        )
    return float(info)


def _score_pair(
    law_probs: np.ndarray,
    current: tuple[int, int],
    true_next: tuple[int, int],
    n_slots: int,
    n_cabinets: int,
    held_start: int,
) -> tuple[float, int]:
    mass = frame_probability(
        law_probs, current, true_next, n_slots, n_cabinets, held_start
    )
    hit = hard_frame(law_probs, current, true_next, n_slots, n_cabinets, held_start)
    return mass, hit


def ring_means(gates: dict) -> dict[str, list[float]]:
    """The address-grid rule, with no μ draw. This is the self-check, not a seed."""
    world = gates["world"]
    score = gates["score"]
    n_slots = int(world["n_slots"])
    n_steps = int(world["n_steps"])
    n_cabinets = int(world["n_cabinets"])
    held_start = int(world["held_start"])
    radius = float(world["radius"])
    lam = float(score["rls_lambda"])
    beta = float(score["beta"])
    slot_coef = float(score["slot_coef"])
    cab_coef = float(score["cabinet_coef"])
    tol = float(score["match_tol"])
    coords_bank = slot_circle(n_slots, radius)
    names = ("unsnapped", "snap", "seq_delta", "history", "memoryless")
    totals = {name: np.zeros(n_steps, dtype=np.float64) for name in names}
    hard = np.zeros(n_steps, dtype=np.float64)
    rows = 0
    for start_slot in range(n_slots):
        for law in LAWS:
            rows += 1
            state = empty_map(lam)
            delta = empty_delta()
            cabinet, slot = 0, start_slot
            observed: list[StepObs] = []
            snap_state = empty_map(lam)
            for step in range(n_steps):
                true_next = apply_law(law, cabinet, slot, n_slots, n_cabinets, held_start)
                current_obs = StepObs(
                    cabinet=cabinet,
                    slot=slot,
                    coords=coords_bank[slot].copy(),
                    x=coords_bank[slot].copy(),
                )
                observed.append(current_obs)
                unread = np.zeros(2, dtype=np.float64)
                law_probs = _predict_map(
                    state, current_obs, unread, n_slots, slot_coef, cab_coef
                )
                snap_probs = _predict_map(
                    snap_state, current_obs, unread, n_slots, slot_coef, cab_coef
                )
                delta_probs = law_probs_from_delta(delta, slot, n_slots, slot_coef, cab_coef)
                hist_probs, _empty = history_law_probs(
                    observed,
                    coords_bank,
                    radius,
                    tol,
                    n_slots,
                    n_cabinets,
                    held_start,
                )
                mem_probs, _empty = history_law_probs(
                    observed[-1:],
                    coords_bank,
                    radius,
                    tol,
                    n_slots,
                    n_cabinets,
                    held_start,
                )
                current = (cabinet, slot)
                mass, hit = _score_pair(
                    law_probs, current, true_next, n_slots, n_cabinets, held_start
                )
                totals["unsnapped"][step] += mass
                hard[step] += hit
                totals["snap"][step] += _score_pair(
                    snap_probs, current, true_next, n_slots, n_cabinets, held_start
                )[0]
                totals["seq_delta"][step] += _score_pair(
                    delta_probs, current, true_next, n_slots, n_cabinets, held_start
                )[0]
                totals["history"][step] += _score_pair(
                    hist_probs, current, true_next, n_slots, n_cabinets, held_start
                )[0]
                totals["memoryless"][step] += _score_pair(
                    mem_probs, current, true_next, n_slots, n_cabinets, held_start
                )[0]
                nxt_obs = StepObs(
                    cabinet=true_next[0],
                    slot=true_next[1],
                    coords=coords_bank[true_next[1]].copy(),
                    x=coords_bank[true_next[1]].copy(),
                )
                moves = _cabinet_move(cabinet, true_next[0], n_cabinets, held_start)
                state = write_map(
                    state,
                    current_obs.coords,
                    nxt_obs.coords,
                    moves,
                    lam,
                    beta,
                    snap=False,
                )
                snap_state = write_map(
                    snap_state,
                    current_obs.coords,
                    nxt_obs.coords,
                    moves,
                    lam,
                    beta,
                    snap=True,
                )
                delta = write_delta(
                    delta,
                    float(circ_delta(slot, true_next[1], n_slots)),
                    moves,
                    beta,
                )
                cabinet, slot = true_next
    scale = float(rows)
    return {
        "unsnapped_by_step": (totals["unsnapped"] / scale).tolist(),
        "snap_by_step": (totals["snap"] / scale).tolist(),
        "seq_delta_by_step": (totals["seq_delta"] / scale).tolist(),
        "history_by_step": (totals["history"] / scale).tolist(),
        "memoryless_by_step": (totals["memoryless"] / scale).tolist(),
        "unsnapped_hard_by_step": (hard / scale).tolist(),
    }


def assert_ring(gates: dict) -> None:
    got = ring_means(gates)
    ref = gates["address_grid"]
    atol = float(ref["ring_atol"])
    for key in (
        "unsnapped_by_step",
        "snap_by_step",
        "seq_delta_by_step",
        "history_by_step",
        "memoryless_by_step",
        "unsnapped_hard_by_step",
    ):
        if not np.allclose(got[key], ref[key], atol=atol, rtol=0.0):
            raise SystemExit(f"ring self-check failed for {key}: got {got[key]} ref {ref[key]}")


def _rows(cabinets: list[int], n_slots: int) -> list[tuple[int, int, str]]:
    return [
        (cabinet, slot, law)
        for cabinet in cabinets
        for slot in range(n_slots)
        for law in LAWS
    ]


def _digest(parts: list[np.ndarray]) -> str:
    hasher = hashlib.sha256()
    for part in parts:
        hasher.update(np.ascontiguousarray(part).tobytes())
    return hasher.hexdigest()


def run_seed(seed: int, gates: dict) -> dict:
    """One geometry. Persistent grid, i.i.d. laws, shuffled state, single-frame fit."""
    world = gates["world"]
    score = gates["score"]
    fit = gates["fit"]
    n_slots = int(world["n_slots"])
    n_steps = int(world["n_steps"])
    n_cabinets = int(world["n_cabinets"])
    held_start = int(world["held_start"])
    radius = float(world["radius"])
    lam = float(score["rls_lambda"])
    beta = float(score["beta"])
    slot_coef = float(score["slot_coef"])
    cab_coef = float(score["cabinet_coef"])
    tol = float(score["match_tol"])
    lattice = build_lattice(seed, gates)
    train_c = list(range(held_start))
    held_c = list(range(held_start, n_cabinets))
    train_rows = _rows(train_c, n_slots)
    held_rows = _rows(held_c, n_slots)
    if len(train_rows) != int(world["n_train_rows"]) or len(held_rows) != int(world["n_held_rows"]):
        raise RuntimeError("row count does not match the pre-registered grid")

    def run_grid(
        rows: list[tuple[int, int, str]],
        store_entering: bool,
    ) -> dict:
        n_rows = len(rows)
        frame = {
            name: np.zeros((n_steps, n_rows), dtype=np.float64)
            for name in ("unsnapped", "snap", "seq_delta", "history", "memoryless")
        }
        hard = {
            name: np.zeros((n_steps, n_rows), dtype=np.int64)
            for name in ("unsnapped", "snap", "seq_delta", "history", "memoryless")
        }
        law_ids = np.zeros(n_rows, dtype=np.int64)
        addresses = np.zeros(n_rows, dtype=np.int64)
        features = np.zeros((n_steps, n_rows, lattice.dim), dtype=np.float64)
        labels = np.zeros((n_steps, n_rows), dtype=np.int64)
        mismatches = 0
        empty_history = 0
        future_changes = 0
        entering: list[list[MapState]] = []
        currents: list[list[StepObs]] = []
        truths: list[list[tuple[int, int]]] = []
        for row_index, (start_c, start_s, law) in enumerate(rows):
            law_ids[row_index] = LAWS.index(law)
            addresses[row_index] = start_c * n_slots + start_s
            frames = _roll_persistent(
                start_c, start_s, law, n_steps, n_slots, n_cabinets, held_start
            )
            state = empty_map(lam)
            snap_state = empty_map(lam)
            delta = empty_delta()
            observed: list[StepObs] = []
            row_states: list[MapState] = []
            row_currents: list[StepObs] = []
            row_truths: list[tuple[int, int]] = []
            for step in range(n_steps):
                current, miss = _observe(lattice, frames[step][0], frames[step][1])
                nxt, miss_n = _observe(lattice, frames[step + 1][0], frames[step + 1][1])
                mismatches += miss + miss_n
                observed.append(current)
                if store_entering:
                    row_states.append(_clone_map(state))
                    row_currents.append(current)
                    row_truths.append(frames[step + 1])
                bad = encode(
                    lattice,
                    0 if frames[step + 1] != (0, 0) else 1,
                    0 if frames[step + 1] != (0, 0) else 1,
                )
                probs = _predict_map(state, current, nxt.x, n_slots, slot_coef, cab_coef)
                probs_bad = _predict_map(state, current, bad, n_slots, slot_coef, cab_coef)
                if float(np.max(np.abs(probs - probs_bad))) > 1e-12:
                    future_changes += 1
                current_addr = (current.cabinet, current.slot)
                true_next = frames[step + 1]
                frame["unsnapped"][step, row_index], hard["unsnapped"][step, row_index] = _score_pair(
                    probs, current_addr, true_next, n_slots, n_cabinets, held_start
                )
                snap_probs = _predict_map(
                    snap_state, current, nxt.x, n_slots, slot_coef, cab_coef
                )
                frame["snap"][step, row_index], hard["snap"][step, row_index] = _score_pair(
                    snap_probs, current_addr, true_next, n_slots, n_cabinets, held_start
                )
                delta_probs = law_probs_from_delta(
                    delta, current.slot, n_slots, slot_coef, cab_coef
                )
                frame["seq_delta"][step, row_index], hard["seq_delta"][step, row_index] = _score_pair(
                    delta_probs, current_addr, true_next, n_slots, n_cabinets, held_start
                )
                hist_probs, emptied = history_law_probs(
                    observed,
                    lattice.slot_coords,
                    radius,
                    tol,
                    n_slots,
                    n_cabinets,
                    held_start,
                )
                empty_history += emptied
                frame["history"][step, row_index], hard["history"][step, row_index] = _score_pair(
                    hist_probs, current_addr, true_next, n_slots, n_cabinets, held_start
                )
                mem_probs, _mem_empty = history_law_probs(
                    observed[-1:],
                    lattice.slot_coords,
                    radius,
                    tol,
                    n_slots,
                    n_cabinets,
                    held_start,
                )
                frame["memoryless"][step, row_index], hard["memoryless"][step, row_index] = (
                    _score_pair(mem_probs, current_addr, true_next, n_slots, n_cabinets, held_start)
                )
                features[step, row_index] = current.x
                labels[step, row_index] = law_ids[row_index]
                moves = _cabinet_move(
                    current.cabinet, nxt.cabinet, n_cabinets, held_start
                )
                state = write_map(
                    state, current.coords, nxt.coords, moves, lam, beta, snap=False
                )
                snap_state = write_map(
                    snap_state, current.coords, nxt.coords, moves, lam, beta, snap=True
                )
                delta = write_delta(
                    delta,
                    float(circ_delta(current.slot, nxt.slot, n_slots)),
                    moves,
                    beta,
                )
            if store_entering:
                entering.append(row_states)
                currents.append(row_currents)
                truths.append(row_truths)
        return {
            "frame": frame,
            "hard": hard,
            "law_ids": law_ids,
            "addresses": addresses,
            "features": features,
            "labels": labels,
            "mismatches": mismatches,
            "empty_history": empty_history,
            "future_changes": future_changes,
            "entering": entering,
            "currents": currents,
            "truths": truths,
        }

    train = run_grid(train_rows, store_entering=False)
    held = run_grid(held_rows, store_entering=True)
    weights, bias = fit_single_frame(
        train["features"].reshape(-1, lattice.dim),
        train["labels"].reshape(-1),
        len(LAWS),
        int(fit["steps"]),
        float(fit["learning_rate"]),
        float(fit["weight_decay"]),
        (float(fit["betas"][0]), float(fit["betas"][1])),
        float(fit["epsilon"]),
    )
    linear_nonfinite = int(
        (not np.isfinite(weights).all()) or (not np.isfinite(bias).all())
    )
    held_features = held["features"].reshape(-1, lattice.dim)
    if linear_nonfinite:
        linear_probs = np.full((held_features.shape[0], len(LAWS)), np.nan)
        linear_hat = np.zeros(held_features.shape[0], dtype=np.int64)
    else:
        linear_probs = linear_law_probs(held_features, weights, bias)
        linear_hat = np.argmax(linear_probs, axis=1).astype(np.int64)
    linear_labels = held["labels"].reshape(-1)
    linear_correct = (
        int(np.sum(linear_hat == linear_labels)) if not linear_nonfinite else 0
    )
    # Shuffled donor state, same current frame. One permutation per step.
    n_held = len(held_rows)
    shuffle_p = np.zeros((n_steps, n_held), dtype=np.float64)
    for step in range(n_steps):
        perm = np.random.default_rng([seed, 1303, step]).permutation(n_held)
        for row_index in range(n_held):
            donor = int(perm[row_index])
            current = held["currents"][row_index][step]
            donor_state = held["entering"][donor][step]
            probs = law_probs_from_map(
                donor_state, current.coords, current.slot, n_slots, slot_coef, cab_coef
            )
            shuffle_p[step, row_index] = frame_probability(
                probs,
                (current.cabinet, current.slot),
                held["truths"][row_index][step],
                n_slots,
                n_cabinets,
                held_start,
            )
    # i.i.d. law each step. Generator order is held cabinet, slot, then step.
    iid_rows = [(cabinet, slot) for cabinet in held_c for slot in range(n_slots)]
    if len(iid_rows) != int(world["n_iid_rows"]):
        raise RuntimeError("i.i.d. row count drifted")
    iid_rng = np.random.default_rng([seed, 904])
    iid_p = np.zeros((n_steps, len(iid_rows)), dtype=np.float64)
    iid_mismatches = 0
    for row_index, (start_c, start_s) in enumerate(iid_rows):
        state = empty_map(lam)
        cabinet, slot = start_c, start_s
        for step in range(n_steps):
            law = LAWS[int(iid_rng.integers(0, len(LAWS)))]
            true_next = apply_law(law, cabinet, slot, n_slots, n_cabinets, held_start)
            current, miss = _observe(lattice, cabinet, slot)
            nxt, miss_n = _observe(lattice, true_next[0], true_next[1])
            iid_mismatches += miss + miss_n
            probs = _predict_map(
                state, current, nxt.x, n_slots, slot_coef, cab_coef
            )
            iid_p[step, row_index] = frame_probability(
                probs,
                (current.cabinet, current.slot),
                true_next,
                n_slots,
                n_cabinets,
                held_start,
            )
            moves = _cabinet_move(current.cabinet, nxt.cabinet, n_cabinets, held_start)
            state = write_map(
                state, current.coords, nxt.coords, moves, lam, beta, snap=False
            )
            cabinet, slot = true_next
    mi = plug_in_mi(held["law_ids"], held["addresses"])
    shuffled_laws = held["law_ids"][np.random.default_rng([seed, 2606]).permutation(n_held)]
    mi_gap = mi - plug_in_mi(shuffled_laws, held["addresses"])
    digest = _digest(
        [
            held["frame"]["unsnapped"],
            held["frame"]["snap"],
            held["frame"]["seq_delta"],
            iid_p,
            shuffle_p,
            linear_hat,
        ]
    )
    return {
        "seed": seed,
        "frame": held["frame"],
        "hard": held["hard"],
        "law_ids": held["law_ids"],
        "train_law_ids": train["law_ids"],
        "mismatches": held["mismatches"] + train["mismatches"] + iid_mismatches,
        "empty_history": held["empty_history"] + train["empty_history"],
        "future_changes": held["future_changes"] + train["future_changes"],
        "shuffle_p": shuffle_p,
        "iid_p": iid_p,
        "linear_correct": linear_correct,
        "linear_n": int(linear_labels.shape[0]),
        "linear_nonfinite": linear_nonfinite,
        "mi": mi,
        "mi_gap": mi_gap,
        "digest": digest,
        "train_cabinets": train_c,
        "held_cabinets": held_c,
    }


def _mean_steps(frame: np.ndarray, steps: tuple[int, ...]) -> float:
    return float(np.mean(frame[list(steps)]))


def _by_step(frame: np.ndarray) -> list[float]:
    return [float(np.mean(frame[step])) for step in range(frame.shape[0])]


def _by_law(frame: np.ndarray, law_ids: np.ndarray) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for index, law in enumerate(LAWS):
        mask = law_ids == index
        out[law] = [float(np.mean(frame[step, mask])) for step in range(frame.shape[0])]
    return out


def _log_mean(frame: np.ndarray, steps: tuple[int, ...]) -> float:
    slab = frame[list(steps)]
    return float(np.mean(np.log(np.maximum(slab, 1e-300))))


def evaluate(seeds: list[dict], gates: dict, bitwise_match: bool) -> dict:
    """Pool the seeds and apply the pre-registered lines. A void outranks a miss."""
    world = gates["world"]
    survive = gates["survive"]
    void = gates["void"]
    unsnapped = np.stack([seed["frame"]["unsnapped"] for seed in seeds], axis=0)
    snap = np.stack([seed["frame"]["snap"] for seed in seeds], axis=0)
    history = np.stack([seed["frame"]["history"] for seed in seeds], axis=0)
    memoryless = np.stack([seed["frame"]["memoryless"] for seed in seeds], axis=0)
    seq_delta = np.stack([seed["frame"]["seq_delta"] for seed in seeds], axis=0)
    hard_u = np.stack([seed["hard"]["unsnapped"] for seed in seeds], axis=0)
    primary = list(PRIMARY)
    per_seed_primary = [float(np.mean(unsnapped[i, primary])) for i in range(len(seeds))]
    pooled_u = [float(np.mean(unsnapped[:, step])) for step in range(unsnapped.shape[1])]
    pooled_s = [float(np.mean(snap[:, step])) for step in range(snap.shape[1])]
    pooled_h = [float(np.mean(history[:, step])) for step in range(history.shape[1])]
    pooled_m = [float(np.mean(memoryless[:, step])) for step in range(memoryless.shape[1])]
    pooled_d = [float(np.mean(seq_delta[:, step])) for step in range(seq_delta.shape[1])]
    pooled_hard = [float(np.mean(hard_u[:, step])) for step in range(hard_u.shape[1])]
    primary_u = float(np.mean(unsnapped[:, primary]))
    primary_m = float(np.mean(memoryless[:, primary]))
    linear_by_seed = [
        seed["linear_correct"] / seed["linear_n"] for seed in seeds
    ]
    linear_pooled = float(
        sum(seed["linear_correct"] for seed in seeds) / sum(seed["linear_n"] for seed in seeds)
    )
    iid_by_seed = [_mean_steps(seed["iid_p"], PRIMARY) for seed in seeds]
    shuffle_pooled = float(
        np.mean(np.stack([seed["shuffle_p"] for seed in seeds], axis=0)[:, primary])
    )
    law_ids = seeds[0]["law_ids"]
    train_ids = seeds[0]["train_law_ids"]
    shares = []
    for ids in (law_ids, train_ids):
        for index in range(len(LAWS)):
            shares.append(float(np.mean(ids == index)))
    overlap = len(set(seeds[0]["train_cabinets"]) & set(seeds[0]["held_cabinets"]))
    decode_mismatches = int(sum(seed["mismatches"] for seed in seeds))
    future_changes = int(sum(seed["future_changes"] for seed in seeds))
    empty_history = int(sum(seed["empty_history"] for seed in seeds))
    nonfinite = int(sum(seed["linear_nonfinite"] for seed in seeds))
    mi_gaps = [float(seed["mi_gap"]) for seed in seeds]
    spread = float(max(per_seed_primary) - min(per_seed_primary))
    step2_by_seed = [float(np.mean(unsnapped[i, 2])) for i in range(len(seeds))]
    step3_by_seed = [float(np.mean(unsnapped[i, 3])) for i in range(len(seeds))]
    spread2 = float(max(step2_by_seed) - min(step2_by_seed))
    spread3 = float(max(step3_by_seed) - min(step3_by_seed))

    survive_lines: list[dict] = []

    def keep(name: str, ok: bool, observed: float, bound: float) -> None:
        survive_lines.append(
            {"name": name, "ok": bool(ok), "observed": observed, "bound": bound}
        )

    keep(
        "step0_matches_mixture",
        abs(pooled_u[0] - pooled_m[0]) <= survive["step0_abs_diff_max"],
        abs(pooled_u[0] - pooled_m[0]),
        survive["step0_abs_diff_max"],
    )
    keep("unsnapped_step1_min", pooled_u[1] >= survive["unsnapped_step1_min"], pooled_u[1], survive["unsnapped_step1_min"])
    keep("unsnapped_step1_max", pooled_u[1] <= survive["unsnapped_step1_max"], pooled_u[1], survive["unsnapped_step1_max"])
    keep("unsnapped_step2_min", pooled_u[2] >= survive["unsnapped_step2_min"], pooled_u[2], survive["unsnapped_step2_min"])
    keep("unsnapped_step2_max", pooled_u[2] <= survive["unsnapped_step2_max"], pooled_u[2], survive["unsnapped_step2_max"])
    keep("unsnapped_step3_min", pooled_u[3] >= survive["unsnapped_step3_min"], pooled_u[3], survive["unsnapped_step3_min"])
    keep("unsnapped_step3_max", pooled_u[3] <= survive["unsnapped_step3_max"], pooled_u[3], survive["unsnapped_step3_max"])
    keep("unsnapped_hard_step2", pooled_hard[2] >= survive["unsnapped_hard_step2_min"], pooled_hard[2], survive["unsnapped_hard_step2_min"])
    keep("unsnapped_hard_step3", pooled_hard[3] >= survive["unsnapped_hard_step3_min"], pooled_hard[3], survive["unsnapped_hard_step3_min"])
    hist_later = float(np.mean(history[:, primary]))
    keep("history_later", hist_later >= survive["history_steps_1_to_3_min"], hist_later, survive["history_steps_1_to_3_min"])
    gap_h = pooled_h[1] - pooled_u[1]
    keep("history_leads_step1", gap_h >= survive["history_minus_unsnapped_step1_min"], gap_h, survive["history_minus_unsnapped_step1_min"])
    gap2 = pooled_u[2] - pooled_s[2]
    gap3 = pooled_u[3] - pooled_s[3]
    keep("snap_gap_step2", gap2 >= survive["unsnapped_minus_snap_step2_min"], gap2, survive["unsnapped_minus_snap_step2_min"])
    keep("snap_gap_step3", gap3 >= survive["unsnapped_minus_snap_step3_min"], gap3, survive["unsnapped_minus_snap_step3_min"])
    keep("snap_step2_max", pooled_s[2] <= survive["snap_step2_max"], pooled_s[2], survive["snap_step2_max"])
    keep("snap_step3_max", pooled_s[3] <= survive["snap_step3_max"], pooled_s[3], survive["snap_step3_max"])
    keep("snap_step1_min", pooled_s[1] >= survive["snap_step1_min"], pooled_s[1], survive["snap_step1_min"])
    keep("snap_step2_min", pooled_s[2] >= survive["snap_step2_min"], pooled_s[2], survive["snap_step2_min"])
    keep("memoryless_min", primary_m >= survive["memoryless_pooled_min"], primary_m, survive["memoryless_pooled_min"])
    keep("memoryless_max", primary_m <= survive["memoryless_pooled_max"], primary_m, survive["memoryless_pooled_max"])
    lift = primary_u - primary_m
    keep("lift", lift >= survive["unsnapped_minus_memoryless_primary_min"], lift, survive["unsnapped_minus_memoryless_primary_min"])
    keep("seed_spread", spread <= survive["seed_spread_unsnapped_primary_max"], spread, survive["seed_spread_unsnapped_primary_max"])
    keep("seed_spread_step2", spread2 <= survive["seed_spread_step2_max"], spread2, survive["seed_spread_step2_max"])
    keep("seed_spread_step3", spread3 <= survive["seed_spread_step3_max"], spread3, survive["seed_spread_step3_max"])
    keep(
        "each_seed_min",
        min(per_seed_primary) >= survive["each_seed_unsnapped_primary_min"],
        min(per_seed_primary),
        survive["each_seed_unsnapped_primary_min"],
    )
    keep(
        "each_seed_max",
        max(per_seed_primary) <= survive["each_seed_unsnapped_primary_max"],
        max(per_seed_primary),
        survive["each_seed_unsnapped_primary_max"],
    )

    void_lines: list[dict] = []

    def ban(name: str, tripped: bool, observed: float, bound: float) -> None:
        void_lines.append(
            {"name": name, "tripped": bool(tripped), "observed": observed, "bound": bound}
        )

    ban("single_frame_pooled", linear_pooled > void["single_frame_hard_pooled_max"], linear_pooled, void["single_frame_hard_pooled_max"])
    ban("single_frame_seed", max(linear_by_seed) > void["single_frame_hard_seed_max"], max(linear_by_seed), void["single_frame_hard_seed_max"])
    ban("iid_pooled", float(np.mean(iid_by_seed)) > void["iid_primary_pooled_max"], float(np.mean(iid_by_seed)), void["iid_primary_pooled_max"])
    ban("iid_seed", max(iid_by_seed) > void["iid_primary_seed_max"], max(iid_by_seed), void["iid_primary_seed_max"])
    ban("shuffle", shuffle_pooled > void["shuffle_primary_pooled_max"], shuffle_pooled, void["shuffle_primary_pooled_max"])
    ban("future_swap", future_changes > void["future_swap_changes_max"], future_changes, void["future_swap_changes_max"])
    ban("decode", decode_mismatches > void["decode_mismatches_max"], decode_mismatches, void["decode_mismatches_max"])
    above = max(pooled_u[step] - pooled_h[step] for step in range(4))
    ban("above_history", above > void["unsnapped_above_history_max"], above, void["unsnapped_above_history_max"])
    ban("law_share_low", min(shares) < void["law_share_min"], min(shares), void["law_share_min"])
    ban("law_share_high", max(shares) > void["law_share_max"], max(shares), void["law_share_max"])
    ban("cabinet_overlap", overlap > void["cabinet_overlap_max"], overlap, void["cabinet_overlap_max"])
    ban("bitwise", int(not bitwise_match) > void["bitwise_mismatch_max"], int(not bitwise_match), void["bitwise_mismatch_max"])
    ban(
        "step0_leak",
        pooled_u[0] > pooled_m[0] + void["step0_unsnapped_above_memoryless"],
        pooled_u[0] - pooled_m[0],
        void["step0_unsnapped_above_memoryless"],
    )
    ban("mi_gap", max(mi_gaps) > void["mi_gap_max"], max(mi_gaps), void["mi_gap_max"])
    ban("history_empty", empty_history > void["history_empty_max"], empty_history, void["history_empty_max"])
    ban("linear_nonfinite", nonfinite > void["linear_nonfinite_max"], nonfinite, void["linear_nonfinite_max"])
    ban(
        "row_counts",
        len(seeds[0]["law_ids"]) != int(world["n_held_rows"]),
        len(seeds[0]["law_ids"]),
        int(world["n_held_rows"]),
    )

    tripped = [line["name"] for line in void_lines if line["tripped"]]
    missed = [line["name"] for line in survive_lines if not line["ok"]]
    if tripped:
        overall = "VOID"
    elif missed:
        overall = "FAIL"
    else:
        overall = "SURVIVE"

    per_seed = []
    for index, seed in enumerate(seeds):
        per_seed.append(
            {
                "seed": seed["seed"],
                "unsnapped_by_step": _by_step(seed["frame"]["unsnapped"]),
                "snap_by_step": _by_step(seed["frame"]["snap"]),
                "history_by_step": _by_step(seed["frame"]["history"]),
                "memoryless_by_step": _by_step(seed["frame"]["memoryless"]),
                "seq_delta_by_step": _by_step(seed["frame"]["seq_delta"]),
                "unsnapped_hard_by_step": _by_step(seed["hard"]["unsnapped"].astype(np.float64)),
                "unsnapped_primary": per_seed_primary[index],
                "unsnapped_log_primary": _log_mean(seed["frame"]["unsnapped"], PRIMARY),
                "snap_primary": _mean_steps(seed["frame"]["snap"], PRIMARY),
                "history_primary": _mean_steps(seed["frame"]["history"], PRIMARY),
                "memoryless_primary": _mean_steps(seed["frame"]["memoryless"], PRIMARY),
                "seq_delta_primary": _mean_steps(seed["frame"]["seq_delta"], PRIMARY),
                "iid_primary": iid_by_seed[index],
                "shuffle_primary": _mean_steps(seed["shuffle_p"], PRIMARY),
                "linear_hard": linear_by_seed[index],
                "mi": seed["mi"],
                "mi_gap": seed["mi_gap"],
                "digest": seed["digest"],
                "by_law": {
                    "unsnapped": _by_law(seed["frame"]["unsnapped"], seed["law_ids"]),
                    "snap": _by_law(seed["frame"]["snap"], seed["law_ids"]),
                    "history": _by_law(seed["frame"]["history"], seed["law_ids"]),
                    "seq_delta": _by_law(seed["frame"]["seq_delta"], seed["law_ids"]),
                    "memoryless": _by_law(seed["frame"]["memoryless"], seed["law_ids"]),
                },
            }
        )

    return {
        "overall": overall,
        "survive_misses": missed,
        "voids": tripped,
        "survive_lines": survive_lines,
        "void_lines": void_lines,
        "pooled": {
            "unsnapped_by_step": pooled_u,
            "snap_by_step": pooled_s,
            "history_by_step": pooled_h,
            "memoryless_by_step": pooled_m,
            "seq_delta_by_step": pooled_d,
            "unsnapped_hard_by_step": pooled_hard,
            "unsnapped_primary": primary_u,
            "memoryless_primary": primary_m,
            "lift": lift,
            "history_minus_unsnapped_step1": gap_h,
            "unsnapped_minus_snap_step2": gap2,
            "unsnapped_minus_snap_step3": gap3,
            "snap_primary": float(np.mean(snap[:, primary])),
            "history_primary": hist_later,
            "seq_delta_primary": float(np.mean(seq_delta[:, primary])),
            "linear_hard": linear_pooled,
            "iid_primary": float(np.mean(iid_by_seed)),
            "shuffle_primary": shuffle_pooled,
            "seed_spread": spread,
            "seed_spread_step2": spread2,
            "seed_spread_step3": spread3,
            "decode_mismatches": decode_mismatches,
            "future_swap_changes": future_changes,
            "history_empty": empty_history,
            "mi_gap_max": max(mi_gaps),
            "law_share_min": min(shares),
            "law_share_max": max(shares),
        },
        "per_seed": per_seed,
        "bitwise_match": bitwise_match,
    }
