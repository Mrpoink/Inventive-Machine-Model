"""Invariant checks on the excluded debug seed. Run: python -m imm_query_two_step_history.test_invariants"""

from __future__ import annotations

import inspect

import numpy as np

from imm_query_two_step_history import encoder
from imm_query_two_step_history.encoder import closed_form_choice, decode_frames, encode_history
from imm_query_two_step_history.gates import load_gates
from imm_query_two_step_history.world import (
    HYPERNYM,
    MIRROR,
    STAY,
    apply_law,
    build_world,
    exact_tie_mask,
    persistent_trajectories,
)

GATES = load_gates(check=False)
SEED = int(GATES["debug_seed_excluded"])
WORLD = build_world(SEED, GATES)
RADIUS = float(GATES["sigma_radius"])
HELD = persistent_trajectories(WORLD.held_cabinets, WORLD, 5)


def test_norms_superposed() -> None:
    assert np.allclose(np.linalg.norm(WORLD.mu, axis=1), 1.0)
    assert np.allclose(np.linalg.norm(WORLD.sigma, axis=1), 0.08)
    assert WORLD.mu.shape[1] == WORLD.sigma.shape[1] == GATES["d"]


def test_mu_drowns_sigma_in_raw_space() -> None:
    x = HELD.history[:, 2]
    raw_spread = np.linalg.norm(x - x.mean(axis=0), axis=1).mean()
    assert raw_spread > 10 * RADIUS


def test_factorized_decode_exact() -> None:
    c, s, r = decode_frames(HELD.history, WORLD)
    assert np.array_equal(c, HELD.cabinets[:, :3])
    assert np.array_equal(s, HELD.slots[:, :3])
    assert np.allclose(r, WORLD.sigma[HELD.slots[:, :3]])


def test_encoder_has_no_future_argument() -> None:
    for fn in (encoder.encode_history, encoder.decode_rebuild_next, encoder.step_features):
        params = inspect.signature(fn).parameters
        assert not any("future" in p or "next_frame" in p for p in params)
    bad = np.zeros((4, 4, GATES["d"]))
    try:
        encode_history(bad, WORLD, 2, RADIUS)
    except RuntimeError:
        return
    raise AssertionError("encoder accepted four frames")


def test_ties_are_mirror_stay_fixed_points() -> None:
    tie = exact_tie_mask(HELD, WORLD, 2)
    assert int(tie.sum()) == 8 * 2 * 2
    assert set(HELD.next_law[tie].tolist()) == {MIRROR, STAY}
    assert set(HELD.slots[tie, 2].tolist()) == {0, 8}
    assert np.array_equal(tie, exact_tie_mask(HELD, WORLD, 1))


def test_closed_form_hits_every_nontie() -> None:
    feats = encode_history(HELD.history, WORLD, 2, RADIUS)
    k_hat = closed_form_choice(feats, 2)
    tie = exact_tie_mask(HELD, WORLD, 2)
    assert np.all(k_hat[~tie] == HELD.next_law[~tie])
    assert np.all(k_hat[tie] == MIRROR)


def test_tie_rows_predict_same_next_frame() -> None:
    tie = exact_tie_mask(HELD, WORLD, 2)
    c, s = HELD.cabinets[tie, 2], HELD.slots[tie, 2]
    cm, sm = apply_law(c, s, np.full_like(c, MIRROR), WORLD)
    cs, ss = apply_law(c, s, np.full_like(c, STAY), WORLD)
    assert np.array_equal(cm, cs) and np.array_equal(sm, ss)


def test_hypernym_stays_in_split() -> None:
    _, _ = apply_law(WORLD.held_cabinets, np.zeros(8, dtype=np.int64), np.full(8, HYPERNYM), WORLD)
    assert set(WORLD.successor[WORLD.held_cabinets].tolist()) == set(WORLD.held_cabinets.tolist())
    assert set(WORLD.successor[WORLD.train_cabinets].tolist()) == set(WORLD.train_cabinets.tolist())


def test_single_frame_carries_no_k() -> None:
    joint = np.zeros((32, 16, 5))
    np.add.at(joint, (HELD.cabinets[:, 2], HELD.slots[:, 2], HELD.next_law), 1)
    occupied = joint.sum(axis=2) > 0
    per_cell = joint[occupied]
    assert np.all(per_cell == per_cell[:, :1])


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(tests)} invariant checks passed on debug seed {SEED}")


if __name__ == "__main__":
    main()
