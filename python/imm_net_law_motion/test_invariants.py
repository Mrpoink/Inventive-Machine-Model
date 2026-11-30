"""Geometry and wiring checks. Seed 100 is not a scored seed. No gate is fit here."""

from __future__ import annotations

import unittest

import numpy as np

from imm_net_law_motion.features import (
    closed_form_choice,
    collision_mask,
    exact_law_mask,
    net_features,
    path_features,
    template_scores,
)
from imm_net_law_motion.gates import GATE_HASH, gate_hash, load_gates
from imm_net_law_motion.world import (
    HYPERNYM,
    MIRROR,
    PLUS1,
    PLUS3,
    STAY,
    build_world,
    persistent_trajectories,
    roll_law,
)


class NetMotionInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.gates = load_gates(check=True)
        self.world = build_world(100, self.gates)
        self.radius = float(self.gates["sigma_radius"])
        self.held = persistent_trajectories(self.world.held_cabinets, self.world, 5, 2)

    def test_gate_hash_locked(self) -> None:
        self.assertEqual(gate_hash(self.gates), GATE_HASH)

    def test_mirror_twice_is_stay(self) -> None:
        slots = np.arange(16, dtype=np.int64)
        cabinets = np.zeros(16, dtype=np.int64)
        mirror = np.full(16, MIRROR, dtype=np.int64)
        stay = np.full(16, STAY, dtype=np.int64)
        c_m, s_m = roll_law(cabinets, slots, mirror, self.world, 2)
        c_s, s_s = roll_law(cabinets, slots, stay, self.world, 2)
        self.assertTrue(np.array_equal(c_m, c_s))
        self.assertTrue(np.array_equal(s_m, s_s))
        self.assertTrue(np.array_equal(s_m, slots))

    def test_h2_slot_steps(self) -> None:
        slots = np.arange(16, dtype=np.int64)
        cabinets = np.full(16, 24, dtype=np.int64)
        _, plus = roll_law(cabinets, slots, np.full(16, PLUS1), self.world, 2)
        _, plus3 = roll_law(cabinets, slots, np.full(16, PLUS3), self.world, 2)
        self.assertTrue(np.array_equal(plus, (slots + 2) % 16))
        self.assertTrue(np.array_equal(plus3, (slots + 6) % 16))

    def test_held_hypernym_h8_closes_and_plus_laws_share_the_antipode(self) -> None:
        start_c = np.array([24, 31], dtype=np.int64)
        start_s = np.array([0, 3], dtype=np.int64)
        c_h, s_h = roll_law(start_c, start_s, np.full(2, HYPERNYM), self.world, 8)
        self.assertTrue(np.array_equal(c_h, start_c))
        self.assertTrue(np.array_equal(s_h, start_s))
        _, s_plus = roll_law(start_c, start_s, np.full(2, PLUS1), self.world, 8)
        _, s_plus3 = roll_law(start_c, start_s, np.full(2, PLUS3), self.world, 8)
        self.assertTrue(np.array_equal(s_plus, s_plus3))

    def test_h2_features_cannot_tell_mirror_from_stay(self) -> None:
        feat = net_features(self.held.frames[:, 0], self.held.frames[:, 2], self.world, self.radius)
        feat = feat.reshape(8, 16, 5, 5)
        self.assertTrue(np.allclose(feat[:, :, MIRROR], feat[:, :, STAY]))
        self.assertTrue(np.allclose(feat[:, :, PLUS1, 0], 0.25))
        self.assertTrue(np.allclose(feat[:, :, PLUS3, 0], 0.75))
        self.assertTrue(np.allclose(feat[:, :, HYPERNYM, 4], 1.0))
        self.assertTrue(np.allclose(feat[:, :, PLUS1, 4], 0.0))
        self.assertFalse(np.allclose(feat[:, :, PLUS1], feat[:, :, PLUS3]))

    def test_collision_mask_is_every_mirror_and_stay_row(self) -> None:
        mask = collision_mask(
            self.held.cabinets[:, 0], self.held.slots[:, 0], self.held.label, self.world, 2
        )
        expect = (self.held.label == MIRROR) | (self.held.label == STAY)
        self.assertTrue(np.array_equal(mask, expect))
        self.assertEqual(int(mask.sum()), 256)

    def test_template_sits_on_the_ceiling(self) -> None:
        scores = template_scores(self.held.frames[:, 0], self.held.frames[:, 2], self.world, self.radius, 2)
        pred = scores.argmax(axis=1)
        correct = int((pred == self.held.label).sum())
        self.assertEqual(correct, 512)
        mirror_stay = scores[:, MIRROR] == scores[:, STAY]
        self.assertTrue(bool(mirror_stay.all()))

    def test_path_closed_form_is_the_history_ceiling(self) -> None:
        feats = path_features(self.held.frames[:, :3], self.world, self.radius)
        pred = closed_form_choice(feats, 2)
        self.assertEqual(int((pred == self.held.label).sum()), 624)
        ties = exact_law_mask(feats, 2).sum(axis=1) > 1
        self.assertEqual(int(ties.sum()), 32)

    def test_h1_template_matches_closed_form(self) -> None:
        one = persistent_trajectories(self.world.held_cabinets, self.world, 5, 1)
        template = template_scores(one.frames[:, 0], one.frames[:, 1], self.world, self.radius, 1).argmax(1)
        closed = closed_form_choice(path_features(one.frames[:, :2], self.world, self.radius), 1)
        self.assertTrue(np.array_equal(template, closed))
        self.assertGreaterEqual(int((template == one.label).sum()), int(0.9 * len(one.label)))

    def test_net_ignores_the_middle_and_the_path_does_not(self) -> None:
        base = net_features(self.held.frames[:, 0], self.held.frames[:, 2], self.world, self.radius)
        middle = self.held.frames.copy()
        middle[:, 1] = 0.0
        scrambled = net_features(middle[:, 0], middle[:, 2], self.world, self.radius)
        self.assertTrue(np.allclose(base, scrambled))
        path = path_features(self.held.frames[:, :3], self.world, self.radius)
        path_mid = path_features(middle[:, :3], self.world, self.radius)
        self.assertFalse(np.allclose(path, path_mid))

    def test_splits_and_balance(self) -> None:
        self.assertEqual(int(np.intersect1d(self.world.train_cabinets, self.world.held_cabinets).size), 0)
        counts = np.bincount(self.held.label, minlength=5)
        self.assertTrue(np.array_equal(counts, np.full(5, 128)))


if __name__ == "__main__":
    unittest.main()
