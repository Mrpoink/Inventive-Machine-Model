# Attention over motion — pre-registration

Written before seeds 0, 1, 2, 3 and fresh seed 7. Debug seed 100 is excluded.

gate_hash: `1d43b27462c5365ac2dd086de3818d1ee24f5ed77eb71ad80a41824d4cc15c6d`

The hash is SHA-256 of the compact sorted JSON of the gate blob in code
(`gates`, `arms`, `features`, `laws`). It is not a hash of this markdown file.

## Claim

Can attention over unlabeled motion steps recover the law index k as well as
rebuild-fit s, without a mode bit? The observation has no mode bit, no
law-name label, and no oracle k. μ and σ stay frozen. When a pick exists,
emit is that law, then rebuild. k is drawn uniformly and independently of the
address (c, s). Chance is 0.20 over five laws.

This file does not re-open query-only open-k. A single lattice point was
already FAIL. The single-frame attention arms are eligible ablations of that
fact. If either of them scores k above 0.35 on pooled seeds 0–3, blind seeds
2–3, or fresh seed 7, the run is VOID.

Shared slot isometries are plus1, plus3, and mirror. Stay is the identity.
Hypernym moves the cabinet. Mirror and stay agree on slots 0 and 8. A pass
may miss those ties. Separating only residual classes is not a pass:
within-isometry accuracy has to clear 0.60, and its shuffle and noise have
to fall to 0.40 or below.

## Scores

Attention, for each consecutive pair of frames:

- query: the unlabeled difference frame[t+1] − frame[t]
- key for law ℓ: the displacement of ℓ from the decoded before-address,
  rebuilt as lattice vectors, with no mode channel
- logit: the mean over edges of −||query − key||²

The scale is raw squared Euclidean length. There is no 1/√d factor and no
fitted temperature. Softmax uses temperature 1. Argmax breaks a tie toward
the lowest law index. Softmax and argmax on one arm read one score array.
A single frame has no edge, so the score row is 0.

`attended_neg_sqdist` uses that logit. The margin floor is 0.50. On this
scale one slot chord is about 0.019 and one orthonormal cabinet step is 2,
so 0.50 is wider than a slot chord and narrower than a cabinet move. That is
the same floor the geometry-cue campaign used for negative squared distance.
It is not refit after the run.

`explained_step` is the fraction of decoded steps the candidate law rebuilds.
Floor 0.50. That is the rebuild-fit baseline s from the geometry-cue campaign.
The baseline counts on this same world are locked below. A mismatch voids the
run. Those counts were published before this file. They are not a target to fit.

## What a pass is

An eligible arm SURVIVES only when pooled seeds 0–3, blind seeds 2–3, and
fresh seed 7 all clear k≥0.50, t1≥0.50, t4≥0.40, wrong-law t1≤0.25,
wrong-label k≤0.25, zero/shuffle/noise k≤0.35, within-isometry ≥0.60, and
within-isometry shuffle and noise ≤0.40.

The same three splits must clear the margin floor of the arm's native score.
The margin is the mean gap between the best score and the runner-up. If the
margin is below the floor, the arm is FALSIFIED even when argmax accuracy is
above chance.

within-isometry above 0.45 while the shuffled features stay above 0.45 is VOID.
Winner is the surviving eligible arm with the highest pooled k. Ties follow
`winner_order`, which lists the rebuild scorer first. An attention arm whose
prediction hash equals `law_scorer` on every scored seed is the same pick.
It cannot outrank `law_scorer`, and it is not a new win. If none survive, the
winner is NONE and the campaign is FAIL. If some survive and some do not, the
campaign is PARTIAL. PASS only if every eligible arm survives. The single-frame
arms are eligible and are expected to miss these gates, so a step-specific
result is PARTIAL. NONE is not a general model. PARTIAL is not a query-only
recovery and is not a new mechanism when the picks match s.

## Eligible

attention_step_argmax, attention_step_softmax, attention_orbit_argmax,
attention_orbit_softmax, attention_point_argmax, attention_point_softmax,
law_scorer.

- Step attention: one unlabeled before→after pair. Softmax and argmax.
- Orbit attention: three frames of the same hidden step, x, law(x), law²(x).
  Same logit, averaged over the two edges. Softmax and argmax.
- Single-frame attention: the before frame alone. No step. Expected miss.
- Rebuild scorer: s on the three-frame orbit. Head-to-head baseline.

## Not eligible

constant_prior, mode_bits, oracle_rebuild, one_demo (a pair on a fresh
address; control only). Mode bits and oracle k contain the law index. They
cannot win.

## Traps

Shuffle re-pairs an item's continuation with another item. The first frame
stays. Noise adds N(0, 1) to every frame, then rescores. Zero replaces the
frames with zeros, then rescores. wrong-label is the fraction of picks equal
to k+1 (mod 5). wrong-law t1 rolls out the pick and compares it to the
rollout of k+1.

## Protocol VOID if

- clean decode of x is not exact, or the μ/σ hashes change during a seed
- oracle t1 < 0.90, or oracle wrong-law t1 > 0.25
- mode-bit k < 0.95, shuffled mode k > 0.35, zeroed mode k > 0.35, or the mode channel kept under geometry noise < 0.95
- one-demo k < 0.80, or its zero/shuffle/noise k > 0.35
- constant-prior k > 0.35
- either single-frame attention arm has test k > 0.35 on pooled, blind, or fresh
- plugin MI gap I(k; address) − I(k shuffled; address) on seeds 0–3 exceeds 0.10 bits
- a softmax arm and its argmax twin have different score hashes
- law_scorer on seeds 0–3 is not 4003/4096 correct, or its mirror/stay collisions are not 186
- law_scorer on fresh seed 7 is not 994/1024 correct
- an eligible arm has within-isometry > 0.45 and shuffled within-isometry > 0.45
- a scored record uses seed 100
- an eligible spec contains k, is marked query-only, or carries a mode or oracle observation

## Gate blob

```json
{
  "arms": {
    "attention_orbit_argmax": {
      "contains_k": false,
      "eligible": true,
      "frames": 3,
      "native_score": "attended_neg_sqdist",
      "observation": "unlabeled_orbit",
      "pick": "argmax",
      "query_only": false,
      "role": "attempt"
    },
    "attention_orbit_softmax": {
      "contains_k": false,
      "eligible": true,
      "frames": 3,
      "native_score": "attended_neg_sqdist",
      "observation": "unlabeled_orbit",
      "pick": "softmax",
      "query_only": false,
      "role": "attempt"
    },
    "attention_point_argmax": {
      "contains_k": false,
      "eligible": true,
      "frames": 1,
      "native_score": "attended_neg_sqdist",
      "observation": "single_frame",
      "pick": "argmax",
      "query_only": false,
      "role": "ablation"
    },
    "attention_point_softmax": {
      "contains_k": false,
      "eligible": true,
      "frames": 1,
      "native_score": "attended_neg_sqdist",
      "observation": "single_frame",
      "pick": "softmax",
      "query_only": false,
      "role": "ablation"
    },
    "attention_step_argmax": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "attended_neg_sqdist",
      "observation": "unlabeled_step",
      "pick": "argmax",
      "query_only": false,
      "role": "attempt"
    },
    "attention_step_softmax": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "attended_neg_sqdist",
      "observation": "unlabeled_step",
      "pick": "softmax",
      "query_only": false,
      "role": "attempt"
    },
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
    "law_scorer": {
      "contains_k": false,
      "eligible": true,
      "frames": 3,
      "native_score": "explained_step",
      "observation": "law_orbit_frames",
      "pick": "argmax",
      "query_only": false,
      "role": "baseline"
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
    }
  },
  "features": [
    "query_unlabeled_frame_difference",
    "key_law_step_from_decoded_before",
    "logit_mean_neg_squared_euclidean",
    "raw_scale_no_sqrt_d",
    "temperature_one",
    "pool_mean_over_edges",
    "single_frame_zeros",
    "no_mode_bit",
    "no_law_id_channel",
    "tie_break_lowest_index"
  ],
  "gates": {
    "attack_salt": 11,
    "attention_scale": "raw_squared_euclidean",
    "baseline_collision_n": 186,
    "baseline_fresh_k_correct": 994,
    "baseline_fresh_n": 1024,
    "baseline_k_correct": 4003,
    "baseline_n": 4096,
    "blind_seeds": [
      2,
      3
    ],
    "cabinet_law": 4,
    "chance": 0.2,
    "claim": "Can attention over unlabeled motion steps recover law k as well as rebuild-fit s, without mode bits? A single frame is not a claimed win. The same picks as s are not a new win.",
    "constant_prior_k_max": 0.35,
    "d_mu": 56,
    "d_slot": 8,
    "debug_seed_excluded": 100,
    "demo_salt": 23,
    "eligible": [
      "attention_step_argmax",
      "attention_step_softmax",
      "attention_orbit_argmax",
      "attention_orbit_softmax",
      "attention_point_argmax",
      "attention_point_softmax",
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
      "attended_neg_sqdist": 0.5,
      "explained_step": 0.5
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
      "step": 5
    },
    "noise_trap_std": 1.0,
    "one_demo_k_min": 0.8,
    "open_k_min": 0.5,
    "open_t1_min": 0.5,
    "open_t4_min": 0.4,
    "oracle_t1_min": 0.9,
    "oracle_wrong_t1_max": 0.25,
    "point_arms": [
      "attention_point_argmax",
      "attention_point_softmax"
    ],
    "point_k_max": 0.35,
    "query_only_claimed": false,
    "same_picks_rule": "same_prediction_hash_is_not_a_new_win",
    "score_pairs": [
      [
        "attention_step_softmax",
        "attention_step_argmax"
      ],
      [
        "attention_orbit_softmax",
        "attention_orbit_argmax"
      ],
      [
        "attention_point_softmax",
        "attention_point_argmax"
      ]
    ],
    "seeds": [
      0,
      1,
      2,
      3
    ],
    "slot_scale": 0.35,
    "softmax_arm_salt": {
      "attention_orbit_softmax": 10,
      "attention_point_softmax": 20,
      "attention_step_softmax": 0
    },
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
      "attention_step_argmax",
      "attention_orbit_argmax",
      "attention_step_softmax",
      "attention_orbit_softmax",
      "attention_point_argmax",
      "attention_point_softmax"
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
