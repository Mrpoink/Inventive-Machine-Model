# Alternate orthogonal law geometries — pre-registration

Written before seeds 0, 1, 2, 3 and fresh seed 7. Debug seed 100 is excluded.

gate_hash: `5bb85474fbd2a7e0ccd5f2c86222d66e34ff14464c832326d3c865cf74f022c9`

The hash is SHA-256 of the compact sorted JSON of the gate blob in code
(`gates`, `arms`, `features`, `laws`). It is not a hash of this markdown file.

## Claim

Pick the law index k from one unlabeled step. The observation has no mode
bit, no law-name label, and no oracle k. μ and σ stay frozen. Decode the
current frame to a lattice point, apply each candidate law to that point,
and pick the law that rebuilds the next frame. k is drawn uniformly and
independently of the address (c, s).

This file does not re-open query-only open-k. One frame has no step, so
every law scores 0. If a single-frame or query-only control clears 0.35,
the run is VOID. Query-only is never a pass.

Two scores read the same emission. Vector compare keeps the slot radius.
Address compare decodes the emission back to a cabinet and a slot. Two
positive radius scales share an angle, so they share a next address on
every slot. Lowest-index tie-break then never selects `radius_half`.
That address arm stays eligible. A failure there is a falsification of
address separability, not a reason to drop the arm.

## Banks

Geometry, six laws, chance 1/6. Isometries are rot90, rot180, rot270, and
axis_swap. radius2 and radius_half are not isometries.

- rot90, rot180, rot270: quarter turns of the slot plane (slot +4, +8, +12).
- radius2, radius_half: multiply σ by 2 or by 1/2. The angle stays.
- axis_swap: swap the two circle axes (slot → 4 − slot).

Arithmetic, ten laws, chance 1/10. The original plus1 and plus3 stay in the
bank. Added steps are plus2 and plus4 through plus7. Mirror, stay, and
hypernym stay too. Isometries are the seven translations and mirror.

Original five-law bank (plus1, plus3, mirror, stay, hypernym) is a harness
only. It is not eligible. Chance there is 1/5.

## Known ties

Lowest index wins. A tie is a definition of the maps, checked before seeds.

- `geo_vector`: rot90 and axis_swap on slots 0, 8.
- `geo_vector`: rot180 and axis_swap on slots 6, 14.
- `geo_vector`: rot270 and axis_swap on slots 4, 12.
- `geo_address`: rot90 and axis_swap on slots 0, 8.
- `geo_address`: rot180 and axis_swap on slots 6, 14.
- `geo_address`: rot270 and axis_swap on slots 4, 12.
- `geo_address`: radius2 and radius_half on slots all 16.
- `geo_address`: radius2 and axis_swap on slots 2, 10.
- `geo_address`: radius_half and axis_swap on slots 2, 10.
- `arith_address`: plus2 and mirror on slots 7, 15.
- `arith_address`: plus4 and mirror on slots 6, 14.
- `arith_address`: plus6 and mirror on slots 5, 13.
- `arith_address`: mirror and stay on slots 0, 8.
- `original_address`: mirror and stay on slots 0, 8.

Distinct plus-k maps are disjoint. A nonzero off-diagonal among plus1 through
plus7 is a broken decoder, and the run is VOID. Mirror against an even
translation, and mirror against stay on slots 0 and 8, are real ties.

The per-law floor is 0.40. Chance is at most 0.20. A law the scorer never
selects fails the floor. A higher-index law in a balanced collision can sit
near one half, and 0.40 leaves room for that sampling without calling a
collapsed law a separation. Within-isometry still has to clear 0.60.
Separating only "isometry versus scale" is not a pass.

## What a pass is

An eligible arm SURVIVES only when pooled seeds 0–3, blind seeds 2–3, and
fresh seed 7 all clear k≥0.50, t1≥0.50, t4≥0.40, wrong-law t1≤0.25,
wrong-label k≤0.25, zero/shuffle/noise k≤0.35, within-isometry ≥0.60,
within-isometry shuffle and noise ≤0.40, minimum per-law recall ≥0.40,
and explained-step margin ≥0.50.

The margin is the mean gap between the best score and the runner-up.
A flat score falsifies the arm even when argmax accuracy is above chance.

within-isometry above 0.45 while the shuffled step stays above 0.45 is VOID.
Winner is the surviving eligible arm with the highest pooled k. Ties follow
`winner_order`, which lists the vector geometry scorer first. If none
survive, the winner is NONE and the campaign is FAIL. If some survive and
some do not, the campaign is PARTIAL. PASS only if every eligible arm
survives. NONE is not a general model. PARTIAL is not a query-only recovery.

## Eligible

geo_vector_step, geo_address_step, arith_step.

Each one sees two frames of the hidden law and no law name. The pick is
argmax of the explained-step score.

## Not eligible

geo_single_frame and arith_single_frame (one frame), geo_query_ridge and
arith_query_ridge (features of x alone; the ridge is fit on train cabinets,
and the test vector has no law id), constant_prior, original_step.

There is no mode-bit arm and no oracle-k arm. A spec that carries either
voids the run.

## Traps

Shuffle re-pairs an item's continuation with another item. The first frame
stays. Noise adds N(0, 1) to every geometry vector, then rescores. Zero
replaces the geometry with zeros, then rescores. wrong-label is the fraction
of picks equal to k+1 (mod the bank size). wrong-law t1 rolls out the pick
and compares it to the rollout of k+1.

## Protocol VOID if

- clean decode of x is not exact, or the μ/σ hashes change during a seed
- the generating law does not explain its own clean step
- a single-frame pick is not the constant 0
- constant-prior k > 0.35 on pooled, blind, or fresh
- a single-frame or query-ridge k > 0.35 on pooled, blind, or fresh
- original-step pooled k < 0.90, t1 < 0.90, or within-isometry < 0.60
- plugin MI gap I(k; address) − I(k shuffled; address) on seeds 0–3 exceeds 0.10 bits, on either the geometry labels or the arithmetic labels
- plus1 through plus7 confuse each other on the clean arithmetic step
- an eligible step arm reports no score collisions
- an eligible arm has within-isometry > 0.45 and shuffled within-isometry > 0.45
- a scored record uses seed 100
- an eligible spec contains k, is marked query-only, or carries a mode bit or an oracle k
- the eligible list disagrees with the arm specs

## Gate blob

```json
{
  "arms": {
    "arith_query_ridge": {
      "bank": "arithmetic",
      "compare": "none",
      "contains_k": false,
      "eligible": false,
      "frames": 1,
      "native_score": "ridge_output",
      "observation": "x",
      "pick": "ridge_argmax",
      "query_only": true,
      "role": "query_control"
    },
    "arith_single_frame": {
      "bank": "arithmetic",
      "compare": "address",
      "contains_k": false,
      "eligible": false,
      "frames": 1,
      "native_score": "explained_step",
      "observation": "single_frame",
      "pick": "argmax",
      "query_only": true,
      "role": "single_frame_control"
    },
    "arith_step": {
      "bank": "arithmetic",
      "compare": "address",
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "explained_step",
      "observation": "unlabeled_step",
      "pick": "argmax",
      "query_only": false,
      "role": "attempt"
    },
    "constant_prior": {
      "bank": "geometry",
      "compare": "none",
      "contains_k": false,
      "eligible": false,
      "frames": 0,
      "native_score": "none",
      "observation": "none",
      "pick": "constant_0",
      "query_only": true,
      "role": "chance_control"
    },
    "geo_address_step": {
      "bank": "geometry",
      "compare": "address",
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "explained_step",
      "observation": "unlabeled_step",
      "pick": "argmax",
      "query_only": false,
      "role": "attempt"
    },
    "geo_query_ridge": {
      "bank": "geometry",
      "compare": "none",
      "contains_k": false,
      "eligible": false,
      "frames": 1,
      "native_score": "ridge_output",
      "observation": "x",
      "pick": "ridge_argmax",
      "query_only": true,
      "role": "query_control"
    },
    "geo_single_frame": {
      "bank": "geometry",
      "compare": "vector",
      "contains_k": false,
      "eligible": false,
      "frames": 1,
      "native_score": "explained_step",
      "observation": "single_frame",
      "pick": "argmax",
      "query_only": true,
      "role": "single_frame_control"
    },
    "geo_vector_step": {
      "bank": "geometry",
      "compare": "vector",
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "explained_step",
      "observation": "unlabeled_step",
      "pick": "argmax",
      "query_only": false,
      "role": "attempt"
    },
    "original_step": {
      "bank": "original",
      "compare": "address",
      "contains_k": false,
      "eligible": false,
      "frames": 2,
      "native_score": "explained_step",
      "observation": "unlabeled_step",
      "pick": "argmax",
      "query_only": false,
      "role": "harness"
    }
  },
  "features": [
    "mu_residual",
    "sigma_residual",
    "per_law_fixed",
    "per_law_displacement",
    "per_law_slot_moved",
    "per_law_cabinet_moved"
  ],
  "gates": {
    "address_sample": "train_then_test_grid",
    "attack_salt": 11,
    "banks": {
      "arithmetic": {
        "iso_laws": [
          0,
          1,
          2,
          3,
          4,
          5,
          6,
          7
        ],
        "laws": [
          "plus1",
          "plus2",
          "plus3",
          "plus4",
          "plus5",
          "plus6",
          "plus7",
          "mirror",
          "stay",
          "hypernym"
        ],
        "n_laws": 10,
        "plus_family": [
          0,
          1,
          2,
          3,
          4,
          5,
          6
        ]
      },
      "geometry": {
        "iso_laws": [
          0,
          1,
          2,
          5
        ],
        "laws": [
          "rot90",
          "rot180",
          "rot270",
          "radius2",
          "radius_half",
          "axis_swap"
        ],
        "n_laws": 6
      },
      "original": {
        "iso_laws": [
          0,
          1,
          2
        ],
        "laws": [
          "plus1",
          "plus3",
          "mirror",
          "stay",
          "hypernym"
        ],
        "n_laws": 5
      }
    },
    "blind_seeds": [
      2,
      3
    ],
    "claim": "Pick k from an unlabeled address step by rebuild-fit. No mode bit, no law-name label, no oracle k. A single frame is not a claimed win. A bank survives only when every law in it is recovered.",
    "collision_arms": [
      "geo_vector_step",
      "geo_address_step",
      "arith_step",
      "original_step"
    ],
    "constant_prior_k_max": 0.35,
    "d_mu": 56,
    "d_slot": 8,
    "debug_seed_excluded": 100,
    "eligible": [
      "geo_vector_step",
      "geo_address_step",
      "arith_step"
    ],
    "emit": "law_on_decoded_lattice_point",
    "flat_zero_arms": [
      "geo_single_frame",
      "arith_single_frame",
      "constant_prior"
    ],
    "fresh_seed": 7,
    "k_draw_order": [
      "geometry_train",
      "arithmetic_train",
      "original_train",
      "geometry_test",
      "arithmetic_test",
      "original_test"
    ],
    "k_sampling": "uniform_independent_of_address",
    "known_ties": {
      "arith_address": [
        [
          "plus2",
          "mirror",
          [
            7,
            15
          ]
        ],
        [
          "plus4",
          "mirror",
          [
            6,
            14
          ]
        ],
        [
          "plus6",
          "mirror",
          [
            5,
            13
          ]
        ],
        [
          "mirror",
          "stay",
          [
            0,
            8
          ]
        ]
      ],
      "geo_address": [
        [
          "rot90",
          "axis_swap",
          [
            0,
            8
          ]
        ],
        [
          "rot180",
          "axis_swap",
          [
            6,
            14
          ]
        ],
        [
          "rot270",
          "axis_swap",
          [
            4,
            12
          ]
        ],
        [
          "radius2",
          "radius_half",
          [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15
          ]
        ],
        [
          "radius2",
          "axis_swap",
          [
            2,
            10
          ]
        ],
        [
          "radius_half",
          "axis_swap",
          [
            2,
            10
          ]
        ]
      ],
      "geo_vector": [
        [
          "rot90",
          "axis_swap",
          [
            0,
            8
          ]
        ],
        [
          "rot180",
          "axis_swap",
          [
            6,
            14
          ]
        ],
        [
          "rot270",
          "axis_swap",
          [
            4,
            12
          ]
        ]
      ],
      "original_address": [
        [
          "mirror",
          "stay",
          [
            0,
            8
          ]
        ]
      ]
    },
    "margin_floors": {
      "explained_step": 0.5
    },
    "match_tol": 0.0001,
    "mi_gap_max": 0.1,
    "mode_bits": "absent",
    "mu_sigma": "frozen",
    "n_held_cab": 8,
    "n_mi_shuffles": 20,
    "n_slots": 16,
    "n_train_cab": 24,
    "noise_rng_salt": 1011,
    "noise_streams": {
      "arithmetic": 1,
      "geometry": 0,
      "original": 2,
      "query_arithmetic": 4,
      "query_geometry": 3
    },
    "noise_trap_std": 1.0,
    "open_k_min": 0.5,
    "open_t1_min": 0.5,
    "open_t4_min": 0.4,
    "original_k_min": 0.9,
    "original_t1_min": 0.9,
    "original_within_iso_min": 0.6,
    "per_law_recall_min": 0.4,
    "plus_family_offdiag_max": 0,
    "point_feature_dim": {
      "arithmetic": 42,
      "geometry": 26
    },
    "query_controls": [
      "geo_single_frame",
      "arith_single_frame",
      "geo_query_ridge",
      "arith_query_ridge",
      "constant_prior"
    ],
    "query_k_max": 0.35,
    "query_only_claimed": false,
    "ridge_lambda": 0.01,
    "seeds": [
      0,
      1,
      2,
      3
    ],
    "single_frame_k_max": 0.35,
    "slot_scale": 0.35,
    "step_frames": 2,
    "test_reps": 8,
    "train_reps": 6,
    "trap_k_max": 0.35,
    "winner_order": [
      "geo_vector_step",
      "arith_step",
      "geo_address_step"
    ],
    "within_iso_fail_max": 0.45,
    "within_iso_pass_min": 0.6,
    "within_iso_trap_max": 0.4,
    "wrong_label_max": 0.25,
    "wrong_law_t1_max": 0.25
  },
  "laws": {
    "arithmetic": [
      "plus1",
      "plus2",
      "plus3",
      "plus4",
      "plus5",
      "plus6",
      "plus7",
      "mirror",
      "stay",
      "hypernym"
    ],
    "geometry": [
      "rot90",
      "rot180",
      "rot270",
      "radius2",
      "radius_half",
      "axis_swap"
    ],
    "original": [
      "plus1",
      "plus3",
      "mirror",
      "stay",
      "hypernym"
    ]
  }
}
```
