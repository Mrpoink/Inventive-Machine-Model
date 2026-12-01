"""Score a slot-delta skip against a full R64 re-emit.

The next lattice point is an observation. It is written into (h, S) after
the emission for that step has already been scored. The emission is not
fed back. The slot arm adds a plane delta to x and does not replace that sum.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from imm_residual_slot_delta.audit import source_audit
from imm_residual_slot_delta.lattice import (
    LAWS,
    SLOT_LAWS,
    Lattice,
    apply_law,
    build_lattice,
    cabinet_residual,
    decode,
    encode,
    packing_scale,
    successor,
)
from imm_residual_slot_delta.model import (
    FullReemit,
    SlotDelta,
    fit_linear_softmax,
    linear_argmax,
    predict_full,
    predict_slot,
    train_full,
    train_slot,
)
from imm_residual_slot_delta.thought import (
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

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
PREREG_PATH = Path(
    "/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/"
    "residual-slot-delta-emission-preregister.md"
)

# SHA-256 of the compact sorted gates blob. Frozen before any scored seed.
EXPECTED_HASH = "e4f42fd566558612e5bf2b910ae0908f391f0b64f79b05dfb9d93124517d7e7f"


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


def _roll(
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
) -> tuple[float, int, int]:
    """Final readout of one emission. Not fed back into the state."""
    cabinet, slot, coords = decode(lattice, yhat)
    angle = float(np.arctan2(coords[1], coords[0]))
    if angle < 0.0:
        angle += 2.0 * np.pi
    slot_cont = angle / (2.0 * np.pi) * n_slots
    moved = 1.0 if cabinet == successor(current[0], n_cabinets, held_start) else 0.0
    probs = law_probs_from_prediction(
        slot_cont, moved, current[1], n_slots, True, slot_coef, cab_coef
    )
    mass = frame_probability(probs, current, true_next, n_slots, n_cabinets, held_start)
    hard = int((cabinet, slot) == true_next)
    return mass, hard, cabinet


def _walk(lattice: Lattice, frames: list[tuple[int, int]], gates: dict) -> dict:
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


def _score_rows(
    lattice: Lattice,
    yhat: np.ndarray,
    current: np.ndarray,
    truth: np.ndarray,
    gates: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    score = gates["score"]
    world = gates["world"]
    n_steps = current.shape[0]
    soft = np.zeros(n_steps, dtype=np.float64)
    hard = np.zeros(n_steps, dtype=np.int64)
    cabinets = np.zeros(n_steps, dtype=np.int64)
    slot_coef = float(score["slot_coef"])
    cab_coef = float(score["cabinet_coef"])
    n_slots = int(world["n_slots"])
    n_cabinets = int(world["n_cabinets"])
    held_start = int(world["held_start"])
    for step in range(n_steps):
        soft[step], hard[step], cabinets[step] = _emission_score(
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
    return soft, hard, cabinets


def _score_split(
    lattice: Lattice,
    yhat: np.ndarray,
    current: np.ndarray,
    truth: np.ndarray,
    gates: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_rows = yhat.shape[0]
    n_steps = yhat.shape[1]
    soft = np.zeros((n_steps, n_rows), dtype=np.float64)
    hard = np.zeros((n_steps, n_rows), dtype=np.int64)
    cabinets = np.zeros((n_steps, n_rows), dtype=np.int64)
    for index in range(n_rows):
        soft[:, index], hard[:, index], cabinets[:, index] = _score_rows(
            lattice, yhat[index], current[index], truth[index], gates
        )
    return soft, hard, cabinets


def _gated_mask(law_ids: np.ndarray) -> np.ndarray:
    wanted = {LAWS.index(law) for law in SLOT_LAWS}
    return np.isin(law_ids, np.array(sorted(wanted), dtype=np.int64))


def _by_step(values: np.ndarray, mask: np.ndarray) -> list[float]:
    return values[:, mask].mean(axis=1).tolist()


def _primary(by_step: list[float], steps: list[int]) -> float:
    return float(np.mean([by_step[step] for step in steps]))


def _by_law(soft: np.ndarray, law_ids: np.ndarray) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for index, law in enumerate(LAWS):
        mask = law_ids == index
        out[law] = soft[:, mask].mean(axis=1).tolist()
    return out


def _law_shares(law_ids: np.ndarray) -> dict[str, float]:
    return {law: float(np.mean(law_ids == index)) for index, law in enumerate(LAWS)}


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
            point = encode(lattice, cabinet, slot)
            hat_c, hat_s, _coords = decode(lattice, point)
            if (hat_c, hat_s) != (cabinet, slot):
                misses += 1
            stripped = cabinet_residual(lattice.mu, lattice.plane, point)
            if float(np.max(np.abs(stripped - lattice.slot_coords[slot]))) > 1e-8:
                misses += 1
    return misses


def _plane_gap(yhat: np.ndarray, x: np.ndarray, plane: np.ndarray) -> float:
    delta = yhat - x
    projected = (delta @ plane) @ plane.T
    return float(np.max(np.linalg.norm(delta - projected, axis=-1)))


def _oracle_plus1(lattice: Lattice, split: dict, gates: dict) -> float:
    """Hand-built slot step on plus1. A coordinate identity, not a trained arm."""
    world = gates["world"]
    score = gates["score"]
    plus1 = split["law_ids"] == LAWS.index("plus1")
    hits = 0
    count = 0
    n_slots = int(world["n_slots"])
    n_cabinets = int(world["n_cabinets"])
    held_start = int(world["held_start"])
    plane = lattice.plane
    for index in np.flatnonzero(plus1):
        for step in range(split["x"].shape[1]):
            slot = int(split["current"][index, step, 1])
            nxt_slot = int(split["truth"][index, step, 1])
            delta = lattice.slot_coords[nxt_slot] - lattice.slot_coords[slot]
            yhat = split["x"][index, step] + delta @ plane.T
            _mass, hard, _cabinet = _emission_score(
                lattice,
                yhat,
                (int(split["current"][index, step, 0]), slot),
                (int(split["truth"][index, step, 0]), nxt_slot),
                n_slots,
                n_cabinets,
                held_start,
                float(score["slot_coef"]),
                float(score["cabinet_coef"]),
            )
            hits += hard
            count += 1
    if count == 0:
        return 0.0
    return hits / count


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
    primary = [int(step) for step in gates["primary_steps"]]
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
    rng_cfg = gates["rng"]
    slot_model = SlotDelta(2 + n_feat, hidden, np.random.default_rng([seed, *rng_cfg["slot_init"]]), std)
    basin_model = SlotDelta(2, hidden, np.random.default_rng([seed, *rng_cfg["basin_init"]]), std)
    r64_model = FullReemit(
        dim + n_feat, hidden, dim, np.random.default_rng([seed, *rng_cfg["r64_init"]]), std
    )
    if (
        slot_model.in_dim != int(gates["input"]["slot"])
        or basin_model.in_dim != int(gates["input"]["basin"])
        or r64_model.in_dim != int(gates["input"]["r64"])
    ):
        raise RuntimeError("input width does not match the pre-registered channels")
    loss_slot = train_slot(
        slot_model,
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
        rng=np.random.default_rng([seed, *rng_cfg["slot_train"]]),
    )
    loss_basin = train_slot(
        basin_model,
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
        rng=np.random.default_rng([seed, *rng_cfg["basin_train"]]),
    )
    loss_r64 = train_full(
        r64_model,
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
        rng=np.random.default_rng([seed, *rng_cfg["r64_train"]]),
    )

    def emit_slot(model: SlotDelta, split: dict, use_feat: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        feat = split["feat"] if use_feat else None
        yhat = predict_slot(model, split["x"], feat, lattice.mu, lattice.plane)
        replay = predict_slot(model, split["x"], feat, lattice.mu, lattice.plane)
        soft, hard, cabinets = _score_split(lattice, yhat, split["current"], split["truth"], gates)
        return soft, hard, cabinets, float(np.max(np.abs(yhat - replay)))

    def emit_r64(split: dict) -> tuple[np.ndarray, np.ndarray, float]:
        yhat = predict_full(r64_model, split["x"], split["feat"])
        replay = predict_full(r64_model, split["x"], split["feat"])
        soft, hard, _cabinets = _score_split(lattice, yhat, split["current"], split["truth"], gates)
        return soft, hard, float(np.max(np.abs(yhat - replay)))

    slot_soft, slot_hard, slot_cab, slot_replay = emit_slot(slot_model, held, True)
    basin_soft, basin_hard, _basin_cab, basin_replay = emit_slot(basin_model, held, False)
    r64_soft, r64_hard, r64_replay = emit_r64(held)
    train_slot_soft, _train_slot_hard, _train_cab, _train_replay = emit_slot(slot_model, train, True)
    train_r64_soft, _train_r64_hard, _train_r64_replay = emit_r64(train)
    plane_gap = _plane_gap(
        predict_slot(slot_model, held["x"], held["feat"], lattice.mu, lattice.plane),
        held["x"],
        lattice.plane,
    )
    kept = slot_cab == held["current"][:, :, 0].T
    cabinet_kept = float(np.mean(kept))

    n_held = len(held_rows)
    gated = _gated_mask(held["law_ids"])
    hyper = held["law_ids"] == LAWS.index("hypernym")
    shuffle_soft = np.zeros((n_steps, n_held), dtype=np.float64)
    for step in range(n_steps):
        perm = np.random.default_rng([seed, int(rng_cfg["state_shuffle"][0]), step]).permutation(n_held)
        feat = held["feat"][:, step, :][perm]
        yhat = predict_slot(slot_model, held["x"][:, step, :], feat, lattice.mu, lattice.plane)
        for index in range(n_held):
            shuffle_soft[step, index], _hard, _cab = _emission_score(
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

    iid_pairs = [(cabinet, slot) for cabinet in range(held_start, n_cabinets) for slot in range(n_slots)]
    if len(iid_pairs) != int(world["n_iid_rows"]):
        raise RuntimeError("i.i.d. row count drifted")
    iid_rng = np.random.default_rng([seed, *rng_cfg["iid"]])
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
        yhat = predict_slot(slot_model, walked["x"], walked["feat"], lattice.mu, lattice.plane)
        soft, _hard, _cab = _score_rows(lattice, yhat, walked["current"], walked["truth"], gates)
        iid_soft[:, index] = soft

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

    step = 2
    noise_rng = np.random.default_rng([seed, *rng_cfg["eval_noise"]])
    xi = noise_rng.normal(size=held["x"][:, step, :].shape)
    xi /= np.linalg.norm(xi, axis=1, keepdims=True)
    xi *= tau
    y_clean = predict_slot(slot_model, held["x"][:, step, :], held["feat"][:, step, :], lattice.mu, lattice.plane)
    y_noisy = predict_slot(
        slot_model, held["x"][:, step, :] + xi, held["feat"][:, step, :], lattice.mu, lattice.plane
    )
    y_r64_noisy = predict_full(r64_model, held["x"][:, step, :] + xi, held["feat"][:, step, :])
    y_r64_clean = predict_full(r64_model, held["x"][:, step, :], held["feat"][:, step, :])
    true = held["target"][:, step, :]
    rho = float(np.mean(np.linalg.norm(y_noisy - true, axis=1) / tau))
    gain = float(np.mean(np.linalg.norm(y_noisy - y_clean, axis=1) / tau))
    rho_r64 = float(np.mean(np.linalg.norm(y_r64_noisy - true, axis=1) / tau))
    gain_r64 = float(np.mean(np.linalg.norm(y_r64_noisy - y_r64_clean, axis=1) / tau))

    plus1 = held["law_ids"] == LAWS.index("plus1")
    rank_floor = float(score["rank_singular_min"])
    rank2 = float(np.mean(held["singular"][2, plus1] > rank_floor))
    mi = _plug_in_mi(held["law_ids"], held["addresses"])
    shuffled_laws = held["law_ids"][np.random.default_rng([seed, *rng_cfg["mi_shuffle"]]).permutation(n_held)]
    mi_gap = mi - _plug_in_mi(shuffled_laws, held["addresses"])
    oracle = _oracle_plus1(lattice, held, gates)
    finite = int(
        (not math.isfinite(loss_slot))
        or (not math.isfinite(loss_basin))
        or (not math.isfinite(loss_r64))
        or (not math.isfinite(rho))
        or (not math.isfinite(gain))
        or (not math.isfinite(rho_r64))
        or (not math.isfinite(plane_gap))
        or (not slot_model.finite())
        or (not basin_model.finite())
        or (not r64_model.finite())
        or (not linear_finite)
        or (not np.isfinite(slot_soft).all())
        or (not np.isfinite(basin_soft).all())
        or (not np.isfinite(r64_soft).all())
    )
    digest = _digest(
        [
            slot_soft,
            basin_soft,
            r64_soft,
            held["dual"],
            iid_soft,
            shuffle_soft,
            linear_hat.astype(np.float64),
        ]
    )
    slot_all = slot_soft.mean(axis=1).tolist()
    slot_gated = _by_step(slot_soft, gated)
    basin_gated = _by_step(basin_soft, gated)
    r64_all = r64_soft.mean(axis=1).tolist()
    r64_gated = _by_step(r64_soft, gated)
    memoryless_all = held["memoryless"].mean(axis=1).tolist()
    memoryless_gated = _by_step(held["memoryless"], gated)
    hypernym = _by_step(slot_soft, hyper)
    train_gated = _gated_mask(train["law_ids"])
    return {
        "seed": seed,
        "tau": tau,
        "d_min": d_min,
        "slot_chord": slot_chord,
        "loss_slot": loss_slot,
        "loss_basin": loss_basin,
        "loss_r64": loss_r64,
        "slot_primary": _primary(slot_gated, primary),
        "basin_primary": _primary(basin_gated, primary),
        "r64_primary": _primary(r64_gated, primary),
        "memoryless_slot_primary": _primary(memoryless_gated, primary),
        "slot_all_primary": _primary(slot_all, primary),
        "basin_all_primary": _primary(basin_soft.mean(axis=1).tolist(), primary),
        "r64_all_primary": _primary(r64_all, primary),
        "dual_primary": _primary(held["dual"].mean(axis=1).tolist(), primary),
        "memoryless_primary": _primary(memoryless_all, primary),
        "slot_step0": float(slot_gated[0]),
        "hypernym_primary": _primary(hypernym, primary),
        "slot_hard_primary": _primary(slot_hard.mean(axis=1).tolist(), primary),
        "slot_hard_gated_primary": _primary(_by_step(slot_hard, gated), primary),
        "r64_hard_primary": _primary(r64_hard.mean(axis=1).tolist(), primary),
        "by_step": {
            "slot_all": slot_all,
            "slot_gated": slot_gated,
            "basin_gated": basin_gated,
            "basin_all": basin_soft.mean(axis=1).tolist(),
            "r64_all": r64_all,
            "r64_gated": r64_gated,
            "dual": held["dual"].mean(axis=1).tolist(),
            "memoryless": memoryless_all,
            "memoryless_gated": memoryless_gated,
            "slot_hard_all": slot_hard.mean(axis=1).tolist(),
            "slot_hard_gated": _by_step(slot_hard, gated),
            "r64_hard_all": r64_hard.mean(axis=1).tolist(),
            "dual_hard": held["dual_hard"].mean(axis=1).tolist(),
            "rail": held["rail"].mean(axis=1).tolist(),
            "hypernym": hypernym,
        },
        "by_law": {
            "slot": _by_law(slot_soft, held["law_ids"]),
            "basin": _by_law(basin_soft, held["law_ids"]),
            "r64": _by_law(r64_soft, held["law_ids"]),
            "dual": _by_law(held["dual"], held["law_ids"]),
            "memoryless": _by_law(held["memoryless"], held["law_ids"]),
        },
        "train_slot_primary": _primary(_by_step(train_slot_soft, train_gated), primary),
        "train_slot_all_primary": _primary(train_slot_soft.mean(axis=1).tolist(), primary),
        "train_r64_all_primary": _primary(train_r64_soft.mean(axis=1).tolist(), primary),
        "slot_hard_gated_hits": int(slot_hard[primary][:, gated].sum()),
        "slot_hard_gated_n": int(slot_hard[primary][:, gated].size),
        "slot_hard_hits": int(slot_hard[primary].sum()),
        "slot_hard_n": int(slot_hard[primary].size),
        "rail_hits": int(held["rail"].sum()),
        "rail_n": int(held["rail"].size),
        "query_hits": query_hits,
        "query_n": query_n,
        "query_k": query_hits / query_n,
        "iid_primary": _primary(iid_soft.mean(axis=1).tolist(), primary),
        "iid_by_step": iid_soft.mean(axis=1).tolist(),
        "shuffle_primary": _primary(_by_step(shuffle_soft, gated), primary),
        "shuffle_by_step": shuffle_soft.mean(axis=1).tolist(),
        "future_changes": int(held["future_changes"]),
        "decode_mismatches": int(held["mismatches"] + train["mismatches"] + iid_misses + geometry_misses),
        "teacher_code_gap": float(held["code_gap"]),
        "replay_gap": max(slot_replay, basin_replay, r64_replay),
        "rank2_plus1_step2": rank2,
        "mi_gap": float(mi_gap),
        "law_share_train": _law_shares(train["law_ids"]),
        "law_share_held": _law_shares(held["law_ids"]),
        "rho": rho,
        "gain": gain,
        "rho_r64": rho_r64,
        "gain_r64": gain_r64,
        "plane_gap": plane_gap,
        "cabinet_kept": cabinet_kept,
        "oracle_plus1": oracle,
        "nonfinite": finite,
        "n_held": n_held,
        "n_gated": int(np.sum(gated)),
        "digest": digest,
    }


def _primary_ok(value: float, low: float, high: float) -> bool:
    return math.isfinite(value) and low <= value <= high


def _mean_key(seeds: list[dict], key: str) -> float:
    return float(np.mean([seed[key] for seed in seeds]))


def _mean_step(seeds: list[dict], arm: str, step: int) -> float:
    return float(np.mean([seed["by_step"][arm][step] for seed in seeds]))


def judge(seeds: list[dict], gates: dict, *, repeat_ok: bool, official: bool) -> dict:
    """Voids outrank a miss. The word uses the scored seeds only."""
    void_cfg = gates["void"]
    survive_cfg = gates["survive"]
    voids: list[str] = []
    if gates.get("mode_bits") or gates.get("test_law_bit") or gates.get("test_rebuild_between_steps"):
        voids.append("mode_bit_or_test_snap")
    if official and not repeat_ok:
        voids.append("bitwise_mismatch")
    if not seeds:
        voids.append("no_seeds")
    slot = _mean_key(seeds, "slot_primary") if seeds else float("nan")
    basin = _mean_key(seeds, "basin_primary") if seeds else float("nan")
    r64 = _mean_key(seeds, "r64_primary") if seeds else float("nan")
    memoryless_slot = _mean_key(seeds, "memoryless_slot_primary") if seeds else float("nan")
    r64_all = _mean_key(seeds, "r64_all_primary") if seeds else float("nan")
    dual = _mean_key(seeds, "dual_primary") if seeds else float("nan")
    memoryless = _mean_key(seeds, "memoryless_primary") if seeds else float("nan")
    slot_hard = _mean_key(seeds, "slot_hard_primary") if seeds else float("nan")
    step0 = _mean_key(seeds, "slot_step0") if seeds else float("nan")
    hypernym = _mean_key(seeds, "hypernym_primary") if seeds else float("nan")
    query_hits = int(sum(seed["query_hits"] for seed in seeds))
    query_n = int(sum(seed["query_n"] for seed in seeds))
    query_k = query_hits / query_n if query_n else float("nan")
    iid = _mean_key(seeds, "iid_primary") if seeds else float("nan")
    shuffle = _mean_key(seeds, "shuffle_primary") if seeds else float("nan")
    gaps = [seed["slot_primary"] - seed["basin_primary"] for seed in seeds]
    seeds_clearing = int(sum(gap >= float(survive_cfg["seed_gap_min"]) for gap in gaps))
    rail = float(np.mean([float(np.mean(seed["by_step"]["rail"])) for seed in seeds])) if seeds else float("nan")

    if any(seed["nonfinite"] for seed in seeds):
        voids.append("nonfinite")
    if any(seed["n_held"] != int(gates["world"]["n_held_rows"]) for seed in seeds):
        voids.append("held_rows")
    if sum(seed["decode_mismatches"] for seed in seeds) > int(void_cfg["decode_mismatches_max"]):
        voids.append("decode_mismatch")
    if sum(seed["future_changes"] for seed in seeds) > int(void_cfg["future_swap_changes_max"]):
        voids.append("future_swap")
    if any(seed["teacher_code_gap"] > 1e-8 for seed in seeds):
        voids.append("teacher_force")
    if any(seed["replay_gap"] > 1e-12 for seed in seeds):
        voids.append("replay_mismatch")
    if any(seed["rank2_plus1_step2"] < float(void_cfg["rank2_plus1_step2_min"]) for seed in seeds):
        voids.append("snapped_map")
    if any(seed["query_k"] > float(void_cfg["query_k_seed_max"]) for seed in seeds):
        voids.append("query_k_seed")
    if query_n and (
        query_k > float(void_cfg["query_k_pooled_max"]) or query_k < float(void_cfg["query_k_pooled_min"])
    ):
        voids.append("query_k_pooled")
    if step0 > float(void_cfg["slot_step0_max"]):
        voids.append("step0_leak")
    if basin > float(void_cfg["basin_slot_primary_max"]):
        voids.append("basin_alone_names_the_point")
    if iid > float(void_cfg["slot_iid_primary_max"]) or any(
        seed["iid_primary"] > float(void_cfg["slot_iid_seed_max"]) for seed in seeds
    ):
        voids.append("iid_persistent")
    if slot >= float(void_cfg["shuffle_high_min"]) and abs(slot - shuffle) <= float(void_cfg["shuffle_gap_max"]):
        voids.append("shuffle_unused_thought")
    if any(min(seed["by_step"]["rail"]) < float(void_cfg["hard_rail_address_min"]) for seed in seeds):
        voids.append("hard_rail")
    if slot_hard > rail + float(void_cfg["hard_above_rail"]):
        voids.append("above_hard_rail")
    if not _primary_ok(dual, float(void_cfg["dual_primary_min"]), float(void_cfg["dual_primary_max"])):
        voids.append("dual_instrument_primary")
    if seeds and not _primary_ok(
        _mean_step(seeds, "dual", 2), float(void_cfg["dual_step2_min"]), float(void_cfg["dual_step2_max"])
    ):
        voids.append("dual_instrument_step2")
    if seeds and not _primary_ok(
        _mean_step(seeds, "dual", 3), float(void_cfg["dual_step3_min"]), float(void_cfg["dual_step3_max"])
    ):
        voids.append("dual_instrument_step3")
    dual_step2 = [seed["by_step"]["dual"][2] for seed in seeds]
    dual_step3 = [seed["by_step"]["dual"][3] for seed in seeds]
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
    if any(seed["mi_gap"] > float(void_cfg["mi_gap_max"]) for seed in seeds):
        voids.append("mi_gap")
    if r64_all > float(void_cfg["r64_all_primary_max"]):
        voids.append("r64_control")
    if hypernym > float(void_cfg["hypernym_primary_max"]):
        voids.append("hypernym_leak")
    if any(seed["plane_gap"] > float(void_cfg["plane_gap_max"]) for seed in seeds):
        voids.append("plane_gap")
    if any(seed["cabinet_kept"] < float(void_cfg["cabinet_kept_min"]) for seed in seeds):
        voids.append("cabinet_not_kept")
    if any(seed["oracle_plus1"] < float(void_cfg["oracle_slot_min"]) for seed in seeds):
        voids.append("oracle_slot")

    gap_basin = slot - basin
    gap_memory = slot - memoryless_slot
    gap_r64 = slot - r64
    lines = {
        "slot_minus_basin_pooled": gap_basin >= float(survive_cfg["slot_minus_basin_pooled_min"]),
        "slot_minus_memoryless_pooled": gap_memory >= float(survive_cfg["slot_minus_memoryless_pooled_min"]),
        "slot_minus_r64_pooled": gap_r64 >= float(survive_cfg["slot_minus_r64_pooled_min"]),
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
    pooled_steps = {}
    if seeds:
        for arm in seeds[0]["by_step"]:
            pooled_steps[arm] = [_mean_step(seeds, arm, step) for step in range(4)]
    return {
        "overall": overall,
        "voids": voids,
        "survive_lines": lines,
        "pooled": {
            "slot_primary": slot,
            "basin_primary": basin,
            "r64_primary": r64,
            "memoryless_slot_primary": memoryless_slot,
            "slot_minus_basin": gap_basin,
            "slot_minus_memoryless": gap_memory,
            "slot_minus_r64": gap_r64,
            "slot_all_primary": _mean_key(seeds, "slot_all_primary") if seeds else float("nan"),
            "r64_all_primary": r64_all,
            "basin_all_primary": _mean_key(seeds, "basin_all_primary") if seeds else float("nan"),
            "dual_primary": dual,
            "memoryless_primary": memoryless,
            "slot_hard_primary": slot_hard,
            "slot_hard_gated_primary": _mean_key(seeds, "slot_hard_gated_primary") if seeds else float("nan"),
            "hard_rail": rail,
            "slot_step0": step0,
            "hypernym_primary": hypernym,
            "query_k": query_k,
            "query_hits": query_hits,
            "query_n": query_n,
            "iid_primary": iid,
            "shuffle_primary": shuffle,
            "seeds_gap_clearing": seeds_clearing,
            "seed_gaps_basin": gaps,
            "by_step": pooled_steps,
            "train_slot_primary": _mean_key(seeds, "train_slot_primary") if seeds else float("nan"),
            "train_r64_all_primary": _mean_key(seeds, "train_r64_all_primary") if seeds else float("nan"),
            "rho": _mean_key(seeds, "rho") if seeds else float("nan"),
            "gain": _mean_key(seeds, "gain") if seeds else float("nan"),
            "rho_r64": _mean_key(seeds, "rho_r64") if seeds else float("nan"),
            "cabinet_kept": _mean_key(seeds, "cabinet_kept") if seeds else float("nan"),
            "plane_gap": max((seed["plane_gap"] for seed in seeds), default=float("nan")),
            "oracle_plus1": _mean_key(seeds, "oracle_plus1") if seeds else float("nan"),
        },
    }


def _public(seed: dict) -> dict:
    return {key: value for key, value in seed.items() if key != "digest"}


def _pool_by_law(seeds: list[dict]) -> dict:
    if not seeds:
        return {}
    out: dict[str, dict[str, list[float]]] = {}
    for arm in seeds[0]["by_law"]:
        out[arm] = {}
        for law in LAWS:
            stacked = np.array([seed["by_law"][arm][law] for seed in seeds], dtype=np.float64)
            out[arm][law] = stacked.mean(axis=0).tolist()
    return out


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
        seeds = [int(seed) for seed in gates["scored_seeds"]]
        excluded = {int(seed) for seed in gates["excluded_from_pool"]}
        if any(seed in excluded for seed in seeds):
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
        "campaign": "residual-slot-delta-emission",
        "mode": mode,
        "official": int(official),
        "gate_hash": gate_hash(gates),
        "public_beat_claim": False,
        "is_general_model": False,
        "hard_fails": judged["voids"],
        "overall": judged["overall"],
        "survive_lines": judged["survive_lines"],
        "pooled": judged["pooled"],
        "by_law": _pool_by_law(results),
        "bitwise_match": int(repeat_ok),
        "seeds": [_public(seed) for seed in results],
    }


def main(argv: list[str]) -> None:
    mode = argv[1] if len(argv) > 1 else "scored"
    payload = run_mode(mode)
    text = json.dumps(payload, indent=2)
    if len(argv) > 2:
        Path(argv[2]).write_text(text + "\n")
    else:
        sys.stdout.write(text + "\n")
