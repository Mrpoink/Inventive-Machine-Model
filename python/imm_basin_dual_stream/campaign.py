"""Score the basin emission that reads an unsnapped (h, S).

The next lattice point is an observation. It is written into (h, S) after
the emission for that step has already been scored. The emission is not
fed back, and it is not rebuilt.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from imm_basin_dual_stream.audit import source_audit
from imm_basin_dual_stream.lattice import (
    LAWS,
    Lattice,
    apply_law,
    build_lattice,
    decode,
    encode,
    packing_scale,
    successor,
)
from imm_basin_dual_stream.model import (
    Emission,
    fit_linear_softmax,
    linear_argmax,
    rollout,
    train_emission,
)
from imm_basin_dual_stream.thought import (
    empty_map,
    frame_probability,
    hard_frame,
    law_probs_from_map,
    law_probs_from_prediction,
    ring_table,
    second_singular,
    thought_features,
    write_map,
)

ROOT = Path(__file__).resolve().parents[2]
GATES_PATH = Path(__file__).resolve().parent / "gates.json"
PREREG_PATH = Path(
    "/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/basin-dual-stream-combo-preregister.md"
)

# SHA-256 of the compact sorted gates blob. Frozen before any scored seed.
EXPECTED_HASH = "c236d749b5e7ad2bcdf128769354745e6c105fa356fc87279da6d61c0a3c781b"


def load_gates() -> dict:
    return json.loads(GATES_PATH.read_text())


def gate_hash(gates: dict | None = None) -> str:
    blob = gates if gates is not None else load_gates()
    raw = json.dumps(blob, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def assert_locked(gates: dict, *, require_preregister: bool) -> None:
    digest = gate_hash(gates)
    if not EXPECTED_HASH or digest != EXPECTED_HASH:
        raise SystemExit(f"gate blob drifted: {digest}")
    if require_preregister:
        if not PREREG_PATH.is_file():
            raise SystemExit(f"missing pre-registration at {PREREG_PATH}")
        text = PREREG_PATH.read_text()
        if EXPECTED_HASH not in text:
            raise SystemExit("pre-registration does not cite the gate hash")


def assert_ring(gates: dict) -> None:
    got = ring_table(gates)
    ref = gates["address_grid"]
    atol = float(ref["ring_atol"])
    for key in ("unsnapped_by_step", "unsnapped_hard_by_step", "memoryless_by_step"):
        if not np.allclose(got[key], ref[key], atol=atol, rtol=0.0):
            raise SystemExit(f"ring self-check failed for {key}: got {got[key]}")


def _rows(cabinets: list[int], n_slots: int) -> list[tuple[int, int, str]]:
    return [
        (cabinet, slot, law)
        for cabinet in cabinets
        for slot in range(n_slots)
        for law in LAWS
    ]


def _roll(start_c: int, start_s: int, law: str, n_steps: int, n_slots: int, n_cabinets: int, held_start: int):
    frames = [(start_c, start_s)]
    cabinet, slot = start_c, start_s
    for _ in range(n_steps):
        cabinet, slot = apply_law(law, cabinet, slot, n_slots, n_cabinets, held_start)
        frames.append((cabinet, slot))
    return frames


def _digest(parts: list[np.ndarray]) -> str:
    hasher = hashlib.sha256()
    for part in parts:
        hasher.update(np.ascontiguousarray(part, dtype=np.float64).tobytes())
    return hasher.hexdigest()


def _plug_in_mi(laws: np.ndarray, addresses: np.ndarray) -> float:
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


def _emission_score(
    lattice: Lattice,
    yhat: np.ndarray,
    current: tuple[int, int],
    true_next: tuple[int, int],
    n_slots: int,
    n_cabinets: int,
    held_start: int,
    slot_coef: float,
    cab_coef: float,
) -> tuple[float, int]:
    """Final readout of one emission. Not fed back into the state."""
    cabinet, _slot, coords = decode(lattice, yhat)
    angle = float(np.arctan2(coords[1], coords[0]))
    if angle < 0.0:
        angle += 2.0 * np.pi
    slot_cont = angle / (2.0 * np.pi) * n_slots
    moved = 1.0 if cabinet == successor(current[0], n_cabinets, held_start) else 0.0
    probs = law_probs_from_prediction(
        slot_cont, moved, current[1], n_slots, True, slot_coef, cab_coef
    )
    mass = frame_probability(probs, current, true_next, n_slots, n_cabinets, held_start)
    hard = int((cabinet, _slot) == true_next)
    return mass, hard


def _walk(
    lattice: Lattice,
    frames: list[tuple[int, int]],
    gates: dict,
) -> dict:
    """One trajectory. Features at step t do not read frames after t."""
    world = gates["world"]
    score = gates["score"]
    n_steps = int(world["n_steps"])
    n_slots = int(world["n_slots"])
    n_cabinets = int(world["n_cabinets"])
    held_start = int(world["held_start"])
    lam = float(score["rls_lambda"])
    beta = float(score["beta"])
    slot_coef = float(score["slot_coef"])
    cab_coef = float(score["cabinet_coef"])
    if len(frames) != n_steps + 1:
        raise ValueError("a trajectory needs the start plus one frame per step")
    state = empty_map(lam)
    dim = lattice.dim
    n_feat = int(gates["input"]["features"])
    x = np.zeros((n_steps, dim), dtype=np.float64)
    feat = np.zeros((n_steps, n_feat), dtype=np.float64)
    target = np.zeros((n_steps, dim), dtype=np.float64)
    current = np.zeros((n_steps, 2), dtype=np.int64)
    truth = np.zeros((n_steps, 2), dtype=np.int64)
    dual = np.zeros(n_steps, dtype=np.float64)
    dual_hard = np.zeros(n_steps, dtype=np.int64)
    memoryless = np.zeros(n_steps, dtype=np.float64)
    rail = np.zeros(n_steps, dtype=np.int64)
    singular = np.zeros(n_steps, dtype=np.float64)
    mismatches = 0
    code_gap = 0.0
    for step in range(n_steps):
        cabinet, slot = frames[step]
        nxt_c, nxt_s = frames[step + 1]
        observed = encode(lattice, cabinet, slot)
        hat_c, hat_s, coords = decode(lattice, observed)
        if (hat_c, hat_s) != (cabinet, slot):
            mismatches += 1
        code_gap = max(code_gap, float(np.max(np.abs(observed - encode(lattice, hat_c, hat_s)))))
        x[step] = observed
        feat[step] = thought_features(state, coords)
        if feat.shape[1] != n_feat:
            raise RuntimeError("thought feature width drifted")
        future = encode(lattice, nxt_c, nxt_s)
        hat_n, hat_ns, nxt_coords = decode(lattice, future)
        if (hat_n, hat_ns) != (nxt_c, nxt_s):
            mismatches += 1
        target[step] = future
        current[step] = (hat_c, hat_s)
        truth[step] = (nxt_c, nxt_s)
        singular[step] = second_singular(state.sm)
        law_probs = law_probs_from_map(state, coords, hat_s, n_slots, slot_coef, cab_coef)
        current_addr = (hat_c, hat_s)
        true_next = (nxt_c, nxt_s)
        dual[step] = frame_probability(
            law_probs, current_addr, true_next, n_slots, n_cabinets, held_start
        )
        dual_hard[step] = hard_frame(
            law_probs, current_addr, true_next, n_slots, n_cabinets, held_start
        )
        blank = law_probs_from_prediction(0.0, 0.0, hat_s, n_slots, False, slot_coef, cab_coef)
        memoryless[step] = frame_probability(
            blank, current_addr, true_next, n_slots, n_cabinets, held_start
        )
        rail[step] = int((hat_n, hat_ns) == true_next)
        moves = 1.0 if hat_n == successor(hat_c, n_cabinets, held_start) else 0.0
        state = write_map(state, coords, nxt_coords, moves, beta)
    return {
        "x": x,
        "feat": feat,
        "target": target,
        "current": current,
        "truth": truth,
        "dual": dual,
        "dual_hard": dual_hard,
        "memoryless": memoryless,
        "rail": rail,
        "singular": singular,
        "mismatches": mismatches,
        "code_gap": code_gap,
    }


def _future_feature_changes(lattice: Lattice, frames: list[tuple[int, int]], gates: dict) -> int:
    """Scramble the unseen tail. Step t's thought must stay put."""
    base = _walk(lattice, frames, gates)
    changes = 0
    n_steps = len(frames) - 1
    for step in range(n_steps):
        alt = list(frames)
        nxt = alt[step + 1]
        alt[step + 1] = (0, 1) if nxt == (0, 0) else (0, 0)
        other = _walk(lattice, alt, gates)
        if float(np.max(np.abs(base["feat"][step] - other["feat"][step]))) > 1e-12:
            changes += 1
    return changes


def _score_emission(
    lattice: Lattice,
    yhat: np.ndarray,
    current: np.ndarray,
    truth: np.ndarray,
    gates: dict,
) -> tuple[np.ndarray, np.ndarray]:
    score = gates["score"]
    world = gates["world"]
    n_steps, _two = current.shape
    soft = np.zeros(n_steps, dtype=np.float64)
    hard = np.zeros(n_steps, dtype=np.int64)
    slot_coef = float(score["slot_coef"])
    cab_coef = float(score["cabinet_coef"])
    n_slots = int(world["n_slots"])
    n_cabinets = int(world["n_cabinets"])
    held_start = int(world["held_start"])
    for step in range(n_steps):
        soft[step], hard[step] = _emission_score(
            lattice,
            yhat[step],
            (int(current[step, 0]), int(current[step, 1])),
            (int(truth[step, 0]), int(truth[step, 1])),
            n_slots,
            n_cabinets,
            held_start,
            slot_coef,
            cab_coef,
        )
    return soft, hard


def _mean_steps(values: np.ndarray, steps: list[int]) -> float:
    return float(np.mean(values[steps]))


def _by_law(soft: np.ndarray, law_ids: np.ndarray) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for index, law in enumerate(LAWS):
        mask = law_ids == index
        out[law] = soft[:, mask].mean(axis=1).tolist()
    return out


def _geometry_mismatches(lattice: Lattice) -> int:
    misses = 0
    gram = lattice.mu @ lattice.mu.T
    if float(np.max(np.abs(gram - np.eye(lattice.n_cabinets)))) > 1e-8:
        misses += 1
    plane_gram = lattice.plane.T @ lattice.plane
    if float(np.max(np.abs(plane_gram - np.eye(2)))) > 1e-8:
        misses += 1
    for cabinet in range(lattice.n_cabinets):
        for slot in range(lattice.n_slots):
            hat_c, hat_s, _coords = decode(lattice, encode(lattice, cabinet, slot))
            if (hat_c, hat_s) != (cabinet, slot):
                misses += 1
    return misses


def _law_shares(law_ids: np.ndarray) -> dict[str, float]:
    return {law: float(np.mean(law_ids == index)) for index, law in enumerate(LAWS)}


def run_seed(seed: int, gates: dict) -> dict:
    """One geometry. Train on cabinets 0–23. Score cabinets 24–31."""
    world = gates["world"]
    score = gates["score"]
    fit = gates["fit"]
    model_cfg = gates["model"]
    n_slots = int(world["n_slots"])
    n_steps = int(world["n_steps"])
    n_cabinets = int(world["n_cabinets"])
    held_start = int(world["held_start"])
    dim = int(world["dim"])
    n_feat = int(gates["input"]["features"])
    primary = [int(s) for s in gates["primary_steps"]]
    lattice = build_lattice(seed, gates)
    d_min, slot_chord = packing_scale(lattice)
    tau = float(gates["tau_factor"]) * d_min
    geometry_misses = _geometry_mismatches(lattice)
    train_rows = _rows(list(range(held_start)), n_slots)
    held_rows = _rows(list(range(held_start, n_cabinets)), n_slots)
    if len(train_rows) != int(world["n_train_rows"]) or len(held_rows) != int(world["n_held_rows"]):
        raise RuntimeError("row count does not match the pre-registered grid")

    def gather(rows: list[tuple[int, int, str]], check_future: bool) -> dict:
        n = len(rows)
        x = np.zeros((n, n_steps, dim), dtype=np.float64)
        feat = np.zeros((n, n_steps, n_feat), dtype=np.float64)
        target = np.zeros((n, n_steps, dim), dtype=np.float64)
        current = np.zeros((n, n_steps, 2), dtype=np.int64)
        truth = np.zeros((n, n_steps, 2), dtype=np.int64)
        dual = np.zeros((n_steps, n), dtype=np.float64)
        dual_hard = np.zeros((n_steps, n), dtype=np.int64)
        memoryless = np.zeros((n_steps, n), dtype=np.float64)
        rail = np.zeros((n_steps, n), dtype=np.int64)
        singular = np.zeros((n_steps, n), dtype=np.float64)
        law_ids = np.zeros(n, dtype=np.int64)
        addresses = np.zeros(n, dtype=np.int64)
        mismatches = 0
        future_changes = 0
        code_gap = 0.0
        for index, (cabinet, slot, law) in enumerate(rows):
            frames = _roll(cabinet, slot, law, n_steps, n_slots, n_cabinets, held_start)
            walked = _walk(lattice, frames, gates)
            x[index] = walked["x"]
            feat[index] = walked["feat"]
            target[index] = walked["target"]
            current[index] = walked["current"]
            truth[index] = walked["truth"]
            dual[:, index] = walked["dual"]
            dual_hard[:, index] = walked["dual_hard"]
            memoryless[:, index] = walked["memoryless"]
            rail[:, index] = walked["rail"]
            singular[:, index] = walked["singular"]
            law_ids[index] = LAWS.index(law)
            addresses[index] = cabinet * n_slots + slot
            mismatches += int(walked["mismatches"])
            code_gap = max(code_gap, float(walked["code_gap"]))
            if check_future:
                future_changes += _future_feature_changes(lattice, frames, gates)
        return {
            "x": x,
            "feat": feat,
            "target": target,
            "current": current,
            "truth": truth,
            "dual": dual,
            "dual_hard": dual_hard,
            "memoryless": memoryless,
            "rail": rail,
            "singular": singular,
            "law_ids": law_ids,
            "addresses": addresses,
            "mismatches": mismatches,
            "future_changes": future_changes,
            "code_gap": code_gap,
        }

    train = gather(train_rows, check_future=False)
    held = gather(held_rows, check_future=True)
    epochs = int(model_cfg["epochs"])
    batch = int(model_cfg["batch"])
    lr = float(model_cfg["lr"])
    clip = float(model_cfg["clip"])
    commit = float(gates["commit_weight"])
    hidden = int(gates["hidden"])
    std = float(gates["init_std"])
    x_flat = train["x"].reshape(-1, dim)
    feat_flat = train["feat"].reshape(-1, n_feat)
    y_flat = train["target"].reshape(-1, dim)
    combo = Emission(dim + n_feat, hidden, dim, np.random.default_rng([seed, 11]), std)
    basin = Emission(dim, hidden, dim, np.random.default_rng([seed, 12]), std)
    if combo.in_dim != int(gates["input"]["combo"]) or basin.in_dim != int(gates["input"]["basin"]):
        raise RuntimeError("input width does not match the pre-registered channels")
    loss_combo = train_emission(
        combo,
        x_flat,
        feat_flat,
        y_flat,
        lattice,
        epochs=epochs,
        batch=batch,
        lr=lr,
        clip=clip,
        commit_weight=commit,
        tau=tau,
        rng=np.random.default_rng([seed, 13]),
    )
    loss_basin = train_emission(
        basin,
        x_flat,
        None,
        y_flat,
        lattice,
        epochs=epochs,
        batch=batch,
        lr=lr,
        clip=clip,
        commit_weight=commit,
        tau=tau,
        rng=np.random.default_rng([seed, 14]),
    )

    def emit_split(model: Emission, split: dict, use_feat: bool) -> tuple[np.ndarray, np.ndarray]:
        yhat = rollout(model, split["x"], split["feat"] if use_feat else None)
        replay = rollout(model, split["x"], split["feat"] if use_feat else None)
        soft = np.zeros((n_steps, split["x"].shape[0]), dtype=np.float64)
        hard = np.zeros((n_steps, split["x"].shape[0]), dtype=np.int64)
        for index in range(split["x"].shape[0]):
            soft[:, index], hard[:, index] = _score_emission(
                lattice, yhat[index], split["current"][index], split["truth"][index], gates
            )
        replay_gap = float(np.max(np.abs(yhat - replay)))
        return soft, hard, replay_gap

    combo_soft, combo_hard, combo_replay = emit_split(combo, held, True)
    basin_soft, basin_hard, basin_replay = emit_split(basin, held, False)
    train_combo, _train_hard, _gap = emit_split(combo, train, True)
    train_basin, _train_basin_hard, _gap_b = emit_split(basin, train, False)

    # Donor thought, same current frame.
    n_held = len(held_rows)
    shuffle_soft = np.zeros((n_steps, n_held), dtype=np.float64)
    for step in range(n_steps):
        perm = np.random.default_rng([seed, 1303, step]).permutation(n_held)
        feat = held["feat"][:, step, :][perm]
        yhat = rollout(combo, held["x"][:, step, :], feat)
        for index in range(n_held):
            shuffle_soft[step, index], _hard = _emission_score(
                lattice,
                yhat[index],
                (int(held["current"][index, step, 0]), int(held["current"][index, step, 1])),
                (int(held["truth"][index, step, 0]), int(held["truth"][index, step, 1])),
                n_slots,
                n_cabinets,
                held_start,
                float(score["slot_coef"]),
                float(score["cabinet_coef"]),
            )

    # i.i.d. law each step. Order is held cabinet, slot, then step.
    iid_pairs = [(cabinet, slot) for cabinet in range(held_start, n_cabinets) for slot in range(n_slots)]
    if len(iid_pairs) != int(world["n_iid_rows"]):
        raise RuntimeError("i.i.d. row count drifted")
    iid_rng = np.random.default_rng([seed, 904])
    iid_soft = np.zeros((n_steps, len(iid_pairs)), dtype=np.float64)
    iid_misses = 0
    for index, (cabinet, slot) in enumerate(iid_pairs):
        frames = [(cabinet, slot)]
        for _step in range(n_steps):
            law = LAWS[int(iid_rng.integers(0, len(LAWS)))]
            cabinet, slot = apply_law(law, cabinet, slot, n_slots, n_cabinets, held_start)
            frames.append((cabinet, slot))
        walked = _walk(lattice, frames, gates)
        iid_misses += int(walked["mismatches"])
        yhat = rollout(combo, walked["x"], walked["feat"])
        soft, _hard = _score_emission(lattice, yhat, walked["current"], walked["truth"], gates)
        iid_soft[:, index] = soft

    # Query-k: linear law from the raw frame. Fit on train, score on held.
    train_x = train["x"].reshape(-1, dim)
    train_y = np.repeat(train["law_ids"], n_steps)
    weights, bias = fit_linear_softmax(
        train_x,
        train_y,
        len(LAWS),
        int(fit["steps"]),
        float(fit["learning_rate"]),
        float(fit["weight_decay"]),
        (float(fit["betas"][0]), float(fit["betas"][1])),
        float(fit["epsilon"]),
    )
    linear_finite = bool(np.isfinite(weights).all() and np.isfinite(bias).all())
    held_x = held["x"].reshape(-1, dim)
    held_y = np.repeat(held["law_ids"], n_steps)
    if linear_finite:
        linear_hat = linear_argmax(held_x, weights, bias)
        query_hits = int(np.sum(linear_hat == held_y))
    else:
        linear_hat = np.zeros(held_x.shape[0], dtype=np.int64)
        query_hits = 0
    query_n = int(held_y.shape[0])

    # Noise of length tau on the step-2 query. Thought is the clean one.
    step = 2
    noise_rng = np.random.default_rng([seed, 15])
    xi = noise_rng.normal(size=held["x"][:, step, :].shape)
    xi /= np.linalg.norm(xi, axis=1, keepdims=True)
    xi *= tau
    y_clean = rollout(combo, held["x"][:, step, :], held["feat"][:, step, :])
    y_noisy = rollout(combo, held["x"][:, step, :] + xi, held["feat"][:, step, :])
    y_basin_noisy = rollout(basin, held["x"][:, step, :] + xi, None)
    true = held["target"][:, step, :]
    rho = float(np.mean(np.linalg.norm(y_noisy - true, axis=1) / tau))
    gain = float(np.mean(np.linalg.norm(y_noisy - y_clean, axis=1) / tau))
    noised = np.zeros(n_held, dtype=np.float64)
    noised_basin = np.zeros(n_held, dtype=np.float64)
    for index in range(n_held):
        noised[index], _hard = _emission_score(
            lattice,
            y_noisy[index],
            (int(held["current"][index, step, 0]), int(held["current"][index, step, 1])),
            (int(held["truth"][index, step, 0]), int(held["truth"][index, step, 1])),
            n_slots,
            n_cabinets,
            held_start,
            float(score["slot_coef"]),
            float(score["cabinet_coef"]),
        )
        noised_basin[index], _hard = _emission_score(
            lattice,
            y_basin_noisy[index],
            (int(held["current"][index, step, 0]), int(held["current"][index, step, 1])),
            (int(held["truth"][index, step, 0]), int(held["truth"][index, step, 1])),
            n_slots,
            n_cabinets,
            held_start,
            float(score["slot_coef"]),
            float(score["cabinet_coef"]),
        )

    plus1 = held["law_ids"] == LAWS.index("plus1")
    rank_floor = float(score["rank_singular_min"])
    rank2 = float(np.mean(held["singular"][2, plus1] > rank_floor))
    mi = _plug_in_mi(held["law_ids"], held["addresses"])
    shuffled_laws = held["law_ids"][np.random.default_rng([seed, 2606]).permutation(n_held)]
    mi_gap = mi - _plug_in_mi(shuffled_laws, held["addresses"])
    finite = int(
        (not math.isfinite(loss_combo))
        or (not math.isfinite(loss_basin))
        or (not math.isfinite(rho))
        or (not math.isfinite(gain))
        or (not combo.finite())
        or (not basin.finite())
        or (not linear_finite)
        or (not np.isfinite(combo_soft).all())
        or (not np.isfinite(basin_soft).all())
    )
    digest = _digest(
        [
            combo_soft,
            basin_soft,
            held["dual"],
            iid_soft,
            shuffle_soft,
            linear_hat.astype(np.float64),
        ]
    )
    return {
        "seed": seed,
        "tau": tau,
        "d_min": d_min,
        "slot_chord": slot_chord,
        "loss_combo": loss_combo,
        "loss_basin": loss_basin,
        "combo": combo_soft.mean(axis=1).tolist(),
        "basin": basin_soft.mean(axis=1).tolist(),
        "dual": held["dual"].mean(axis=1).tolist(),
        "memoryless": held["memoryless"].mean(axis=1).tolist(),
        "combo_hard": combo_hard.mean(axis=1).tolist(),
        "basin_hard": basin_hard.mean(axis=1).tolist(),
        "dual_hard": held["dual_hard"].mean(axis=1).tolist(),
        "hard_rail": held["rail"].mean(axis=1).tolist(),
        "combo_hard_hits": int(combo_hard.sum()),
        "combo_hard_n": int(combo_hard.size),
        "rail_hits": int(held["rail"].sum()),
        "rail_n": int(held["rail"].size),
        "combo_primary": _mean_steps(combo_soft.mean(axis=1), primary),
        "basin_primary": _mean_steps(basin_soft.mean(axis=1), primary),
        "dual_primary": _mean_steps(held["dual"].mean(axis=1), primary),
        "memoryless_primary": _mean_steps(held["memoryless"].mean(axis=1), primary),
        "combo_hard_primary": _mean_steps(combo_hard.mean(axis=1), primary),
        "by_law": {
            "combo": _by_law(combo_soft, held["law_ids"]),
            "basin": _by_law(basin_soft, held["law_ids"]),
            "dual": _by_law(held["dual"], held["law_ids"]),
            "memoryless": _by_law(held["memoryless"], held["law_ids"]),
        },
        "train_combo_primary": _mean_steps(train_combo.mean(axis=1), primary),
        "train_basin_primary": _mean_steps(train_basin.mean(axis=1), primary),
        "train_combo": train_combo.mean(axis=1).tolist(),
        "query_hits": query_hits,
        "query_n": query_n,
        "query_k": query_hits / query_n,
        "iid_primary": _mean_steps(iid_soft.mean(axis=1), primary),
        "iid_by_step": iid_soft.mean(axis=1).tolist(),
        "shuffle_primary": _mean_steps(shuffle_soft.mean(axis=1), primary),
        "shuffle_by_step": shuffle_soft.mean(axis=1).tolist(),
        "future_changes": int(held["future_changes"]),
        "decode_mismatches": int(held["mismatches"] + train["mismatches"] + iid_misses + geometry_misses),
        "teacher_code_gap": float(held["code_gap"]),
        "replay_gap": max(combo_replay, basin_replay),
        "rank2_plus1_step2": rank2,
        "mi_gap": float(mi_gap),
        "law_share_train": _law_shares(train["law_ids"]),
        "law_share_held": _law_shares(held["law_ids"]),
        "rho": rho,
        "gain": gain,
        "noised_combo_step2": float(np.mean(noised)),
        "noised_basin_step2": float(np.mean(noised_basin)),
        "nonfinite": finite,
        "n_held": n_held,
        "digest": digest,
    }


def _primary_ok(value: float, low: float, high: float) -> bool:
    return math.isfinite(value) and low <= value <= high


def judge(seeds: list[dict], gates: dict, *, repeat_ok: bool, official: bool) -> dict:
    """Voids outrank a miss. The word uses the scored seeds only."""
    void_cfg = gates["void"]
    survive_cfg = gates["survive"]
    primary = [int(s) for s in gates["primary_steps"]]
    voids: list[str] = []
    if gates.get("mode_bits") or gates.get("test_law_bit") or gates.get("test_rebuild_between_steps"):
        voids.append("mode_bit_or_test_snap")
    if official and not repeat_ok:
        voids.append("bitwise_mismatch")
    n = len(seeds)
    if n == 0:
        voids.append("no_seeds")
        n = 1
    combo = float(np.mean([s["combo_primary"] for s in seeds])) if seeds else float("nan")
    basin = float(np.mean([s["basin_primary"] for s in seeds])) if seeds else float("nan")
    dual = float(np.mean([s["dual_primary"] for s in seeds])) if seeds else float("nan")
    memoryless = float(np.mean([s["memoryless_primary"] for s in seeds])) if seeds else float("nan")
    combo_hard = float(np.mean([s["combo_hard_primary"] for s in seeds])) if seeds else float("nan")
    rail = float(np.mean([float(np.mean(s["hard_rail"])) for s in seeds])) if seeds else float("nan")
    step0 = float(np.mean([s["combo"][0] for s in seeds])) if seeds else float("nan")
    query_hits = int(sum(s["query_hits"] for s in seeds))
    query_n = int(sum(s["query_n"] for s in seeds))
    query_k = query_hits / query_n if query_n else float("nan")
    iid = float(np.mean([s["iid_primary"] for s in seeds])) if seeds else float("nan")
    shuffle = float(np.mean([s["shuffle_primary"] for s in seeds])) if seeds else float("nan")
    dual_step2 = [s["dual"][2] for s in seeds]
    dual_step3 = [s["dual"][3] for s in seeds]
    gaps = [s["combo_primary"] - s["basin_primary"] for s in seeds]
    seeds_clearing = int(sum(g >= float(survive_cfg["seed_gap_min"]) for g in gaps))

    def mean_step(key: str, step: int) -> float:
        return float(np.mean([s[key][step] for s in seeds]))

    if any(s["nonfinite"] for s in seeds):
        voids.append("nonfinite")
    if any(s["n_held"] != int(gates["world"]["n_held_rows"]) for s in seeds):
        voids.append("held_rows")
    if sum(s["decode_mismatches"] for s in seeds) > int(void_cfg["decode_mismatches_max"]):
        voids.append("decode_mismatch")
    if sum(s["future_changes"] for s in seeds) > int(void_cfg["future_swap_changes_max"]):
        voids.append("future_swap")
    if any(s["teacher_code_gap"] > 1e-8 for s in seeds):
        voids.append("teacher_force")
    if any(s["replay_gap"] > 1e-12 for s in seeds):
        voids.append("replay_mismatch")
    if any(s["rank2_plus1_step2"] < float(void_cfg["rank2_plus1_step2_min"]) for s in seeds):
        voids.append("snapped_map")
    if any(s["query_k"] > float(void_cfg["query_k_seed_max"]) for s in seeds):
        voids.append("query_k_seed")
    if query_n and (
        query_k > float(void_cfg["query_k_pooled_max"]) or query_k < float(void_cfg["query_k_pooled_min"])
    ):
        voids.append("query_k_pooled")
    if step0 > float(void_cfg["combo_step0_max"]):
        voids.append("step0_leak")
    if basin > float(void_cfg["basin_primary_max"]):
        voids.append("basin_alone_names_the_point")
    if iid > float(void_cfg["combo_iid_primary_max"]) or any(
        s["iid_primary"] > float(void_cfg["combo_iid_seed_max"]) for s in seeds
    ):
        voids.append("iid_persistent")
    if combo >= float(void_cfg["shuffle_high_min"]) and abs(combo - shuffle) <= float(void_cfg["shuffle_gap_max"]):
        voids.append("shuffle_unused_thought")
    if any(min(s["hard_rail"]) < float(void_cfg["hard_rail_address_min"]) for s in seeds):
        voids.append("hard_rail")
    if combo_hard > rail + float(void_cfg["combo_hard_above_rail"]):
        voids.append("above_hard_rail")
    if not _primary_ok(dual, float(void_cfg["dual_primary_min"]), float(void_cfg["dual_primary_max"])):
        voids.append("dual_instrument_primary")
    if not _primary_ok(mean_step("dual", 2), float(void_cfg["dual_step2_min"]), float(void_cfg["dual_step2_max"])):
        voids.append("dual_instrument_step2")
    if not _primary_ok(mean_step("dual", 3), float(void_cfg["dual_step3_min"]), float(void_cfg["dual_step3_max"])):
        voids.append("dual_instrument_step3")
    if official and dual_step2 and (max(dual_step2) - min(dual_step2)) > float(void_cfg["seed_spread_dual_step2_max"]):
        voids.append("dual_step2_spread")
    if official and dual_step3 and (max(dual_step3) - min(dual_step3)) > float(void_cfg["seed_spread_dual_step3_max"]):
        voids.append("dual_step3_spread")
    if not _primary_ok(
        memoryless, float(void_cfg["memoryless_primary_min"]), float(void_cfg["memoryless_primary_max"])
    ):
        voids.append("memoryless_band")
    for seed in seeds:
        for table in (seed["law_share_train"], seed["law_share_held"]):
            for share in table.values():
                if share < float(void_cfg["law_share_min"]) or share > float(void_cfg["law_share_max"]):
                    voids.append("law_share")
    if any(s["mi_gap"] > float(void_cfg["mi_gap_max"]) for s in seeds):
        voids.append("mi_gap")

    gap_basin = combo - basin
    gap_memory = combo - memoryless
    lines = {
        "combo_minus_basin_pooled": gap_basin >= float(survive_cfg["combo_minus_basin_pooled_min"]),
        "combo_minus_memoryless_pooled": gap_memory >= float(survive_cfg["combo_minus_memoryless_pooled_min"]),
        "seeds_gap": seeds_clearing >= int(survive_cfg["min_seeds_gap"]),
    }
    voids = sorted(set(voids))
    if voids:
        overall = "VOID"
    elif all(lines.values()):
        overall = "SURVIVE"
    else:
        overall = "FAIL"
    if not official:
        overall = "not_scored"
    return {
        "overall": overall,
        "voids": voids,
        "survive_lines": lines,
        "pooled": {
            "combo_primary": combo,
            "basin_primary": basin,
            "dual_primary": dual,
            "memoryless_primary": memoryless,
            "combo_minus_basin": gap_basin,
            "combo_minus_memoryless": gap_memory,
            "combo_minus_dual": combo - dual,
            "combo_hard_primary": combo_hard,
            "hard_rail": rail,
            "combo_step0": step0,
            "query_k": query_k,
            "query_hits": query_hits,
            "query_n": query_n,
            "iid_primary": iid,
            "shuffle_primary": shuffle,
            "seeds_gap_clearing": seeds_clearing,
            "combo_by_step": [mean_step("combo", step) for step in range(4)] if seeds else [],
            "basin_by_step": [mean_step("basin", step) for step in range(4)] if seeds else [],
            "dual_by_step": [mean_step("dual", step) for step in range(4)] if seeds else [],
            "memoryless_by_step": [mean_step("memoryless", step) for step in range(4)] if seeds else [],
            "combo_hard_by_step": [mean_step("combo_hard", step) for step in range(4)] if seeds else [],
            "dual_hard_by_step": [mean_step("dual_hard", step) for step in range(4)] if seeds else [],
            "primary_steps": primary,
        },
    }


def _public(seed: dict) -> dict:
    skip = {"digest"}
    return {key: value for key, value in seed.items() if key not in skip}


def run_mode(mode: str) -> dict:
    gates = load_gates()
    require = mode in ("scored", "blind")
    assert_locked(gates, require_preregister=require)
    fails = source_audit()
    if fails:
        raise SystemExit("source audit hard fails: " + ", ".join(fails))
    assert_ring(gates)
    official = mode == "scored"
    if mode == "scored":
        seeds = [int(s) for s in gates["scored_seeds"]]
        excluded = set(int(s) for s in gates["excluded_from_pool"])
        if any(s in excluded for s in seeds):
            raise SystemExit("a scored seed is on the excluded list")
        if seeds[0] != int(gates["repeat_seed"]):
            raise SystemExit("the repeat seed is not the first scored seed")
    elif mode == "blind":
        seeds = [int(gates["blind_seed"])]
    elif mode == "plumbing":
        seeds = [int(gates["plumbing_seed"])]
    else:
        raise SystemExit(f"unknown mode {mode}")
    results = [run_seed(seed, gates) for seed in seeds]
    repeat_ok = True
    if official:
        second = run_seed(int(gates["repeat_seed"]), gates)
        repeat_ok = second["digest"] == results[0]["digest"]
    judged = judge(results, gates, repeat_ok=repeat_ok, official=official)
    return {
        "campaign": "basin-dual-stream-combo",
        "mode": mode,
        "official": int(official),
        "gate_hash": gate_hash(gates),
        "public_beat_claim": False,
        "is_general_model": False,
        "hard_fails": judged["voids"],
        "overall": judged["overall"],
        "survive_lines": judged["survive_lines"],
        "pooled": judged["pooled"],
        "bitwise_match": int(repeat_ok),
        "seeds": [_public(seed) for seed in results],
    }
