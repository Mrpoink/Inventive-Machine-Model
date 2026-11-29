# Geometry cue + law scorer — pre-registration

Written before seeds 0, 1, 2, 3 and fresh seed 7. Debug seed 100 is excluded.

gate_hash: `13ebd2018c835f105e3593a2d4c3de8c2b593f8e0f6753991312092312164f01`

The hash is SHA-256 of the compact sorted JSON of the gate blob in code
(`gates`, `arms`, `features`, `laws`). It is not a hash of this markdown file.

## Claim

Pick the law index k from query-side geometry. The observation has no mode
bit, no law-name label, and no oracle k. μ and σ stay frozen. When a pick
exists, emit is that law, then rebuild. k is drawn uniformly and independently
of the address (c, s). Chance is 0.20 over five laws.

This file does not re-open query-only open-k. A single lattice point was
already FAIL (MI gap 0, k at chance). The point-invariant control is not
eligible. If its test k rises above 0.35, the run is VOID.

Shared slot isometries are plus1, plus3, and mirror. Stay is the identity.
Hypernym moves the cabinet. Mirror and stay agree on slots 0 and 8. A pass
may miss those ties. Separating only residual classes is not a pass:
within-isometry accuracy has to clear 0.60, and its shuffle and noise have
to fall to 0.40 or below.

## What a pass is

An eligible arm SURVIVES only when pooled seeds 0–3, blind seeds 2–3, and
fresh seed 7 all clear k≥0.50, t1≥0.50, t4≥0.40, wrong-law t1≤0.25,
wrong-label k≤0.25, zero/shuffle/noise k≤0.35, within-isometry ≥0.60, and
within-isometry shuffle and noise ≤0.40.

The same three splits must clear the margin floor of the arm's native score.
The margin is the mean gap between the best score and the runner-up.

- `explained_step` is the fraction of observed steps the candidate law rebuilds. Floor 0.50.
- `neg_sqdist` is negative squared distance to the nearest train exemplar. Floor 0.50 on that squared-distance scale. That is wider than one slot chord and narrower than a cabinet move.
- `ridge_output` is the linear prediction of a one-hot law. Floor 0.50 on that output scale.

If the margin is below the floor, the arm is FALSIFIED even when argmax
accuracy is above chance. Prototype softmax and prototype argmax share one
score array. A flat array falsifies both picks for that reason. Softmax is
one seeded draw at temperature 1 from those scores. It is not a second signal.

within-isometry above 0.45 while the shuffled features stay above 0.45 is VOID.
Winner is the surviving eligible arm with the highest pooled k. Ties follow
`winner_order`, which lists the graphed scorer first. If none survive, the
winner is NONE and the campaign is FAIL. If some survive and some do not, the
campaign is PARTIAL. PASS only if every eligible arm survives. NONE is not a
general model. PARTIAL is not a query-only recovery.

## Eligible

multi_view_orbit, law_prototypes_softmax, law_prototypes_argmax,
unlabeled_traj_stubs, invariant_features, law_scorer.

- Multi-view orbit: three frames of the hidden law, x, law(x), law²(x). Pick is argmax of s.
- Law prototypes: one unlabeled displacement exemplar per slot from cabinet 0, grouped by law. The query is the held item's own displacement. Softmax and argmax read the same scores.
- Unlabeled traj stubs: one (x→y) pair of the query item. No law name on the pair.
- Invariant features: eight summaries of the observed steps (signed slot step, cabinet step, sin/cos, fixed-set rates, mirror relation, return rate). A ridge map is fit on train cabinets only. The test vector has no law id.
- Graphed scorer: s(law | frames) = fraction of decoded steps that law rebuilds. Argmax, lowest index on a tie. The graph is this function on the three-frame orbits, and the same function on one frame (no step, s = 0).

## Not eligible

point_invariant (features of x alone), public_multiview (slot offsets 0, +2, +5, the same for every law), constant_prior, mode_bits, oracle_rebuild, one_demo (a pair on a fresh address; control only).

## Traps

Shuffle re-pairs an item's continuation with another item. The first frame stays. Prototype shuffle re-pairs y. Noise adds N(0, 1) to every geometry vector, then rescores. Zero replaces the geometry with zeros, then rescores. wrong-label is the fraction of picks equal to k+1 (mod 5). wrong-law t1 rolls out the pick and compares it to the rollout of k+1.

## Protocol VOID if

- clean decode of x is not exact, or the μ/σ hashes change during a seed
- oracle t1 < 0.90, or oracle wrong-law t1 > 0.25
- mode-bit k < 0.95, shuffled mode k > 0.35, zeroed mode k > 0.35, or geometry-noise with the mode channel kept < 0.95
- one-demo k < 0.80, or its zero/shuffle/noise k > 0.35
- constant-prior k > 0.35
- point-invariant test k > 0.35 on pooled, blind, or fresh
- public-multiview test k > 0.35 on pooled, blind, or fresh
- plugin MI gap I(k; address) − I(k shuffled; address) on seeds 0–3 exceeds 0.10 bits
- prototype softmax and argmax score hashes differ
- law_scorer and multi_view_orbit prediction hashes differ
- mirror/stay score collisions on the law scorer are zero
- an eligible arm has within-isometry > 0.45 and shuffled within-isometry > 0.45
- a scored record uses seed 100
- an eligible spec contains k, is marked query-only, or carries a mode observation

## Gate blob

```json
{
  "arms": {
    "constant_prior": {
      "contains_k": false,
      "eligible": false,
      "frames": 0,
      "native_score": "none",
      "observation": "none",
      "pick": "constant_0",
      "query_only": false,
      "role": "chance_control"
    },
    "invariant_features": {
      "contains_k": false,
      "eligible": true,
      "frames": 3,
      "native_score": "ridge_output",
      "observation": "address_free_step_features",
      "pick": "ridge_argmax",
      "query_only": false,
      "role": "attempt"
    },
    "law_prototypes_argmax": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "neg_sqdist",
      "observation": "unlabeled_displacement",
      "pick": "argmax",
      "query_only": false,
      "role": "attempt"
    },
    "law_prototypes_softmax": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "neg_sqdist",
      "observation": "unlabeled_displacement",
      "pick": "softmax",
      "query_only": false,
      "role": "attempt"
    },
    "law_scorer": {
      "contains_k": false,
      "eligible": true,
      "frames": 3,
      "native_score": "explained_step",
      "observation": "law_orbit_frames",
      "pick": "argmax",
      "query_only": false,
      "role": "attempt"
    },
    "mode_bits": {
      "contains_k": true,
      "eligible": false,
      "frames": 1,
      "native_score": "one_hot",
      "observation": "x+mode",
      "pick": "argmax",
      "query_only": false,
      "role": "banned_control"
    },
    "multi_view_orbit": {
      "contains_k": false,
      "eligible": true,
      "frames": 3,
      "native_score": "explained_step",
      "observation": "law_orbit_frames",
      "pick": "argmax",
      "query_only": false,
      "role": "attempt"
    },
    "one_demo": {
      "contains_k": false,
      "eligible": false,
      "frames": 2,
      "native_score": "explained_step",
      "observation": "fresh_address_pair",
      "pick": "argmax",
      "query_only": false,
      "role": "demo_control"
    },
    "oracle_rebuild": {
      "contains_k": true,
      "eligible": false,
      "frames": 0,
      "native_score": "none",
      "observation": "oracle_k",
      "pick": "oracle",
      "query_only": false,
      "role": "banned_control"
    },
    "point_invariant": {
      "contains_k": false,
      "eligible": false,
      "frames": 1,
      "native_score": "ridge_output",
      "observation": "x",
      "pick": "ridge_argmax",
      "query_only": false,
      "role": "point_control"
    },
    "public_multiview": {
      "contains_k": false,
      "eligible": false,
      "frames": 3,
      "native_score": "explained_step",
      "observation": "public_slot_offsets",
      "pick": "argmax",
      "query_only": false,
      "role": "camera_control"
    },
    "unlabeled_traj_stubs": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "explained_step",
      "observation": "unlabeled_step",
      "pick": "argmax",
      "query_only": false,
      "role": "attempt"
    }
  },
  "features": [
    "mean_wrapped_slot_step_norm",
    "mean_cabinet_step",
    "mean_cos_slot_step",
    "mean_sin_slot_step",
    "frac_cabinet_fixed",
    "frac_slot_fixed",
    "frac_mirror_relation",
    "frac_return_to_start_slot"
  ],
  "gates": {
    "attack_salt": 11,
    "blind_seeds": [
      2,
      3
    ],
    "cabinet_law": 4,
    "chance": 0.2,
    "claim": "Pick k from query-side geometry. No mode bit, no law-name label, no oracle k. A single lattice point is not a claimed win.",
    "constant_prior_k_max": 0.35,
    "d_mu": 56,
    "d_slot": 8,
    "debug_seed_excluded": 100,
    "demo_salt": 23,
    "eligible": [
      "multi_view_orbit",
      "law_prototypes_softmax",
      "law_prototypes_argmax",
      "unlabeled_traj_stubs",
      "invariant_features",
      "law_scorer"
    ],
    "emit": "law_rebuild",
    "fresh_seed": 7,
    "identity_law": 3,
    "iso_laws": [
      0,
      1,
      2
    ],
    "k_sampling": "uniform_independent_of_address",
    "margin_floors": {
      "explained_step": 0.5,
      "neg_sqdist": 0.5,
      "ridge_output": 0.5
    },
    "mi_gap_max": 0.1,
    "mode_bits_k_min": 0.95,
    "mu_sigma": "frozen",
    "n_held_cab": 8,
    "n_laws": 5,
    "n_mi_shuffles": 20,
    "n_slots": 16,
    "n_train_cab": 24,
    "n_views": 3,
    "noise_rng_salt": 1011,
    "noise_streams": {
      "demo": 4,
      "orbit": 0,
      "point": 3,
      "prototype_x": 1,
      "prototype_y": 2
    },
    "noise_trap_std": 1.0,
    "one_demo_k_min": 0.8,
    "open_k_min": 0.5,
    "open_t1_min": 0.5,
    "open_t4_min": 0.4,
    "oracle_t1_min": 0.9,
    "oracle_wrong_t1_max": 0.25,
    "point_feature_dim": 27,
    "point_k_max": 0.35,
    "prototype_cabinet": 0,
    "public_k_max": 0.35,
    "public_slot_offsets": [
      0,
      2,
      5
    ],
    "query_only_claimed": false,
    "ridge_lambda": 0.01,
    "seeds": [
      0,
      1,
      2,
      3
    ],
    "sequence_feature_dim": 8,
    "slot_scale": 0.35,
    "softmax_salt": 17,
    "softmax_temperature": 1.0,
    "softmax_trap_offsets": [
      1,
      2,
      3,
      4
    ],
    "test_reps": 8,
    "train_reps": 6,
    "traj_frames": 2,
    "trap_k_max": 0.35,
    "winner_order": [
      "law_scorer",
      "multi_view_orbit",
      "unlabeled_traj_stubs",
      "invariant_features",
      "law_prototypes_argmax",
      "law_prototypes_softmax"
    ],
    "within_iso_fail_max": 0.45,
    "within_iso_pass_min": 0.6,
    "within_iso_trap_max": 0.4,
    "wrong_label_max": 0.25,
    "wrong_law_t1_max": 0.25
  },
  "laws": [
    "plus1",
    "plus3",
    "mirror",
    "stay",
    "hypernym"
  ]
}
```
