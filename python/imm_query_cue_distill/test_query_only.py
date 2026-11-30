"""Sanity checks: query-only chooser contract and teacher sanity."""
import inspect

import numpy as np

from .head import QueryOnlyChooser
from .teacher import rebuild_residuals, soft_targets
from .world import N_LAWS, TRAIN_REPS, build_world, make_pairs, make_slot_assign


def test_chooser_forward_takes_x_only():
    params = list(inspect.signature(QueryOnlyChooser.forward).parameters)
    assert params == ["self", "x"]


def test_teacher_recovers_gold_off_ties():
    world = build_world(0)
    rng = np.random.default_rng(0)
    pairs = make_pairs(world, world.train_cabs, TRAIN_REPS, rng, "independent", make_slot_assign(rng))
    q = soft_targets(rebuild_residuals(world, pairs.x, pairs.y, world.train_cabs))
    assert q.shape == (len(pairs.k), N_LAWS)
    off_tie = ~np.isin(pairs.slot, [0, 8])
    assert (q.argmax(1)[off_tie] == pairs.k[off_tie]).all()


def test_hypernym_parent_stays_in_split():
    world = build_world(1)
    assert set(world.parent[world.train_cabs]) <= set(world.train_cabs.tolist())
    assert set(world.parent[world.held_cabs]) <= set(world.held_cabs.tolist())
    assert (world.parent != np.arange(len(world.parent))).all()
