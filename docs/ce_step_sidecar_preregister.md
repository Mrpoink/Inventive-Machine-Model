# CE step sidecar — pre-registration

Written before seeds 0, 1, 2, 3 and fresh seed 7. Debug seed 100 is excluded.

gate_hash: `db250a21ca7a2969af7c3bb2876f7baad9614f1b39fcbb0d21967f0fd996275a`

The hash is SHA-256 of the compact sorted JSON of the gate blob in code
(`gates`, `arms`, `features`, `laws`). It is not a hash of this markdown file.

## Claim

Can a small cross-entropy sidecar, or attention over steps the model has
already stored, recover the law index k from an unlabeled step better than
rebuild-fit s? The query has no mode bit, no law-name label, and no oracle k.
μ and σ stay frozen. Training updates the sidecar only. When a pick exists,
emit is that law, then rebuild. k is drawn uniformly and independently of the
address (c, s). Chance is 0.20 over five laws.

Training may use k as the CE target. The memory bank may store that same
training k as the value of a step it has already seen. The stored vector is
the unlabeled step. The query never carries k, a mode channel, or a law name.
Test rows never enter the fit or the bank.

This file does not re-open query-only open-k. A single lattice point was
already FAIL. The single-frame arms are eligible ablations. If any of them
scores k above 0.35 on pooled seeds 0–3, blind seeds 2–3, or fresh seed 7,
the run is VOID.

Shared slot isometries are plus1, plus3, and mirror. Stay is the identity.
Hypernym moves the cabinet. Mirror and stay agree on slots 0 and 8. A pass
may miss those ties. Separating only residual classes is not a pass:
within-isometry accuracy has to clear 0.60, and its shuffle and noise have
to fall to 0.40 or below.

## Scores

- `ce_linear_delta`: multinomial logistic regression on Δ = after − before.
  Full-batch Adam, cross-entropy, the locked learning rate, epoch count, L2,
  and initialization. The pick is the mode of the temperature-1 softmax.
  The native score is that probability. Margin floor 0.50.
- `ce_mlp_concat`: one hidden ReLU layer on concat(before, after), same loss
  and the same softmax mode. Margin floor 0.50 on the probability.
- Single-frame ablations use the before frame alone, linear and MLP. Expected miss.
- `memory_attention`: keys are the training steps (Δ, or the before frame in
  the ablation). Values are the training k of those steps. The logit is raw
  −||query − key||² with no 1/√d factor. Softmax over keys uses temperature 1.
  The class score is the summed attention mass. Argmax breaks a tie toward the
  lowest law index. The softmax arm draws once from that same mass. Margin
  floor 0.50 on the mass.
- `law_scorer`: s on the three-frame orbit, the rebuild-fit baseline. Floor
  0.50. The baseline counts below are locked. A mismatch voids the run. Those
  counts were published before this file. They are not a target to fit.

There is no learned temperature and no feature standardization.

## What a pass is

An eligible arm SURVIVES only when pooled seeds 0–3, blind seeds 2–3, and
fresh seed 7 all clear k≥0.50, t1≥0.50, t4≥0.40, wrong-law t1≤0.25,
wrong-label k≤0.25, zero/shuffle/noise k≤0.35, within-isometry ≥0.60, and
within-isometry shuffle and noise ≤0.40.

The same three splits must clear the margin floor of the arm's native score.
The margin is the mean gap between the best score and the runner-up. If the
margin is below the floor, the arm is FALSIFIED even when accuracy is above
chance.

within-isometry above 0.45 while the shuffled features stay above 0.45 is VOID.
Winner is the surviving eligible arm with the highest pooled k, except that a
survivor which does not beat rebuild-fit does not outrank `law_scorer` when
the scorer also survives. Ties follow `winner_order`, which lists the rebuild
scorer first.

An arm whose prediction hash equals `law_scorer` on every scored seed is the
same pick. It cannot outrank `law_scorer`, and it is not a new win.

A new win over rebuild-fit requires all of the following. The arm's role is
`attempt`. It SURVIVES. Its picks differ from the scorer. Its k is strictly
higher than the scorer on pooled, blind, and fresh. On the rows where the
scorer's score is not tied, its accuracy is strictly higher than the scorer
on those same three splits. A gain that exists only on the mirror/stay tie
is not a new win. Margin numbers are not ranked across score families. Clearing
the native margin floor is already required to SURVIVE.

If none survive, the winner is NONE and the campaign is FAIL. If some survive
and some do not, the campaign is PARTIAL. PASS only if every eligible arm
survives. The single-frame arms are eligible and are expected to miss these
gates, so a step-specific result is PARTIAL. NONE is not a general model.
PARTIAL is not a query-only recovery and is not a new mechanism when the picks
match s or the nontie rows do not improve.

## Eligible

ce_linear_delta, ce_mlp_concat, ce_linear_point, ce_mlp_point,
memory_attention_argmax, memory_attention_softmax, memory_point_argmax,
memory_point_softmax, law_scorer.

## Not eligible

constant_prior, mode_bits, oracle_rebuild, one_demo (a pair on a fresh
address; control only). Mode bits and oracle k contain the law index. They
cannot win.

## Traps

Shuffle re-pairs an item's continuation with another item. The first frame
stays. The fitted sidecar and the memory bank stay as they were. Noise adds
N(0, 1) to every frame, then rescores. Zero replaces the frames with zeros,
then rescores. wrong-label is the fraction of picks equal to k+1 (mod 5).
wrong-law t1 rolls out the pick and compares it to the rollout of k+1.

## Protocol VOID if

- clean decode of x is not exact, or the μ/σ hashes change during a seed
- a sidecar input width is not the unlabeled geometry width
- oracle t1 < 0.90, or oracle wrong-law t1 > 0.25
- mode-bit k < 0.95, shuffled mode k > 0.35, zeroed mode k > 0.35, or the mode channel kept under geometry noise < 0.95
- one-demo k < 0.80, or its zero/shuffle/noise k > 0.35
- constant-prior k > 0.35
- any single-frame arm has test k > 0.35 on pooled, blind, or fresh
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
    "ce_linear_delta": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "ce_softmax_prob",
      "observation": "unlabeled_delta",
      "pick": "softmax_argmax",
      "query_only": false,
      "role": "attempt"
    },
    "ce_linear_point": {
      "contains_k": false,
      "eligible": true,
      "frames": 1,
      "native_score": "ce_softmax_prob",
      "observation": "single_frame",
      "pick": "softmax_argmax",
      "query_only": false,
      "role": "ablation"
    },
    "ce_mlp_concat": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "ce_softmax_prob",
      "observation": "unlabeled_concat",
      "pick": "softmax_argmax",
      "query_only": false,
      "role": "attempt"
    },
    "ce_mlp_point": {
      "contains_k": false,
      "eligible": true,
      "frames": 1,
      "native_score": "ce_softmax_prob",
      "observation": "single_frame",
      "pick": "softmax_argmax",
      "query_only": false,
      "role": "ablation"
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
    "memory_attention_argmax": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "memory_attention_mass",
      "observation": "memory_unlabeled_step",
      "pick": "argmax",
      "query_only": false,
      "role": "attempt"
    },
    "memory_attention_softmax": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "memory_attention_mass",
      "observation": "memory_unlabeled_step",
      "pick": "softmax",
      "query_only": false,
      "role": "attempt"
    },
    "memory_point_argmax": {
      "contains_k": false,
      "eligible": true,
      "frames": 1,
      "native_score": "memory_attention_mass",
      "observation": "memory_single_frame",
      "pick": "argmax",
      "query_only": false,
      "role": "ablation"
    },
    "memory_point_softmax": {
      "contains_k": false,
      "eligible": true,
      "frames": 1,
      "native_score": "memory_attention_mass",
      "observation": "memory_single_frame",
      "pick": "softmax",
      "query_only": false,
      "role": "ablation"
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
    "linear_ce_on_unlabeled_delta",
    "mlp_ce_on_unlabeled_concat",
    "single_frame_ablation",
    "memory_attention_over_train_steps",
    "memory_values_are_train_k",
    "query_has_no_mode_bit",
    "query_has_no_law_id",
    "no_oracle_k_at_test",
    "lattice_frozen",
    "sidecar_only_train",
    "softmax_temperature_one",
    "adam_full_batch",
    "tie_break_lowest_index",
    "raw_scale_no_sqrt_d",
    "same_picks_not_a_new_win",
    "nontie_gain_required_to_beat_scorer"
  ],
  "gates": {
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_eps": 1e-08,
    "attack_salt": 11,
    "attempt_arms": [
      "ce_linear_delta",
      "ce_mlp_concat",
      "memory_attention_argmax",
      "memory_attention_softmax"
    ],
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
    "claim": "Can a CE sidecar, or attention over steps already stored from training, recover law k from an unlabeled step better than rebuild-fit s? The query has no mode bit and no law id. A single frame is not a claimed win. The same picks as s are not a new win.",
    "constant_prior_k_max": 0.35,
    "d_mu": 56,
    "d_slot": 8,
    "debug_seed_excluded": 100,
    "demo_salt": 23,
    "eligible": [
      "ce_linear_delta",
      "ce_mlp_concat",
      "ce_linear_point",
      "ce_mlp_point",
      "memory_attention_argmax",
      "memory_attention_softmax",
      "memory_point_argmax",
      "memory_point_softmax",
      "law_scorer"
    ],
    "emit": "law_rebuild",
    "fit_salt": {
      "ce_linear_delta": 0,
      "ce_linear_point": 2,
      "ce_mlp_concat": 1,
      "ce_mlp_point": 3
    },
    "fresh_seed": 7,
    "identity_law": 3,
    "init_salt": 41,
    "init_scale": 0.02,
    "iso_laws": [
      0,
      1,
      2
    ],
    "k_sampling": "uniform_independent_of_address",
    "l2": 0.0001,
    "linear_lr": 0.05,
    "margin_floors": {
      "ce_softmax_prob": 0.5,
      "explained_step": 0.5,
      "memory_attention_mass": 0.5
    },
    "mi_gap_max": 0.1,
    "mlp_hidden": 64,
    "mlp_lr": 0.01,
    "mode_bits_k_min": 0.95,
    "mu_sigma": "frozen",
    "n_held_cab": 8,
    "n_laws": 5,
    "n_mi_shuffles": 20,
    "n_slots": 16,
    "n_train_cab": 24,
    "n_views": 3,
    "new_win_rule": "strict_k_and_nontie_on_pooled_blind_fresh",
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
      "ce_linear_point",
      "ce_mlp_point",
      "memory_point_argmax",
      "memory_point_softmax"
    ],
    "point_k_max": 0.35,
    "query_carries_k": false,
    "query_only_claimed": false,
    "same_picks_rule": "same_prediction_hash_is_not_a_new_win",
    "score_pairs": [
      [
        "memory_attention_softmax",
        "memory_attention_argmax"
      ],
      [
        "memory_point_softmax",
        "memory_point_argmax"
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
      "memory_attention_softmax": 0,
      "memory_point_softmax": 20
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
    "train": "sidecar_only",
    "train_epochs": 300,
    "train_reps": 6,
    "traj_frames": 2,
    "trap_k_max": 0.35,
    "winner_order": [
      "law_scorer",
      "ce_mlp_concat",
      "ce_linear_delta",
      "memory_attention_argmax",
      "memory_attention_softmax",
      "ce_linear_point",
      "ce_mlp_point",
      "memory_point_argmax",
      "memory_point_softmax"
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
