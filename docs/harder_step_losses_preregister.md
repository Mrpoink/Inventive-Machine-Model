# Harder step losses — pre-registration

Written before seeds 0, 1, 2, 3 and fresh seed 7. Debug seed 100 is excluded.

gate_hash: `c4bebfd7f24a51c2c518947e1c617e4c5740cdb9e7ce054313b205c93c6fafa5`

The hash is SHA-256 of the compact sorted JSON of the gate blob in code
(`gates`, `arms`, `features`, `laws`). It is not a hash of this markdown file.

## Claim

Can a harder loss on an unlabeled step recover the law index k better than
plain cross-entropy and better than rebuild-fit s? The query has no mode
bit, no law-name label, and no oracle k. μ and σ stay frozen. Training
updates the sidecar only. The residual arm does not train. When a pick
exists, emit is that law, then rebuild. k is drawn uniformly and
independently of the address (c, s). Chance is 0.20 over five laws.

Training may use k as the hinge target, the focal target, or the InfoNCE
same-law label. Distillation uses the rebuild-fit soft label on the
training step instead of k. None of those labels are a channel on the
test query.

A single frame is an ablation. It is not a claimed win. The same picks
as s are not a new win. A gain that exists only on the mirror/stay tie
is not a new win.

Shared slot isometries are plus1, plus3, and mirror. Stay is the identity.
Hypernym moves the cabinet. Mirror and stay agree on slots 0 and 8. A pass
may miss those ties. Separating only residual classes is not a pass:
within-isometry accuracy has to clear 0.60, and its shuffle and noise have
to fall to 0.40 or below.

## Scores

- `hinge_mlp`: Weston-Watkins multi-class hinge on concat(before, after).
  One ReLU layer of width 64. The hinge margin inside the loss is 1.
  Full-batch Adam, the locked learning rate, epoch count, L2, and
  initialization. The pick is the mode of the temperature-1 softmax of
  the logits. The native score is that probability. Floor 0.50.
- `focal_mlp`: focal cross-entropy with gamma 2 and no class-balance
  coefficient. Same trunk, same softmax mode, same probability floor.
- `infonce_mlp`: InfoNCE on that trunk plus a projection of width 32.
  A positive is another training step with the same law. Temperature 0.1
  is inside the loss only. The test score is cosine similarity to the
  mean of the L2-normalized training embeddings of each law. Argmax,
  lowest index on a tie. The cosine floor is 0.10. That is a round floor
  five times the 0.022 squared-distance gap the geometry-cue campaign
  called flat. Cosine is not a probability, so 0.50 is not its unit.
  The floor is not refit after the run.
- `rebuild_residual`: decode the before frame with the frozen bank,
  rebuild every candidate law, and score the negative squared Euclidean
  distance to the after frame. Then argmax. There are no trained weights.
  The law index is the candidate being scored, not an input channel.
  Floor 0.50 on that squared distance, the geometry-cue squared-distance
  floor: wider than one slot chord and narrower than a cabinet move.
  A unique zero whose runner-up is one slot chord can miss it. That miss
  falsifies the arm. It is not a cue to lower the floor.
- `distill_mlp`: the teacher is s on the training pair, renormalized so
  the row sums to 1. The student is the same MLP, trained with soft
  cross-entropy. The test input is the unlabeled pair. Probability floor
  0.50.
- `plain_ce`: the prior MLP cross-entropy on the unlabeled pair, called
  through the same fitter, with that fitter's fit salt. Probability floor
  0.50. It is the control. It is not an attempt, and it cannot be a new
  win. The published pooled count is 2432/4096. The gate does not refit
  the recipe to chase that count.
- `no_step_ce`: the same cross-entropy fitter on the before frame alone.
  Eligible ablation. Expected miss.
- `law_scorer`: s on the three-frame orbit, the rebuild-fit baseline.
  Floor 0.50. The counts below are locked. A mismatch voids the run.
  Those counts were published before this file.

There is no learned temperature and no feature standardization. Margin
numbers are not ranked across score families. Clearing the native margin
floor is required to SURVIVE.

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
on those same three splits.

An attempt beats plain CE when it SURVIVES, its picks differ from `plain_ce`,
and its k is strictly higher on pooled, blind, and fresh. Beating plain CE
does not by itself beat s, and it does not change the winner.

If none survive, the winner is NONE and the campaign is FAIL. If some survive
and some do not, the campaign is PARTIAL. PASS only if every eligible arm
survives. The single-frame arm is eligible and is expected to miss, so a
step-specific result is PARTIAL. NONE is not a general model. PARTIAL is not
a query-only recovery and is not a new mechanism when the picks match s or
the nontie rows do not improve.

## Eligible

hinge_mlp, focal_mlp, infonce_mlp, rebuild_residual, distill_mlp,
plain_ce, no_step_ce, law_scorer.

## Not eligible

constant_prior, mode_bits, oracle_rebuild, one_demo (a pair on a fresh
address; control only). Mode bits and oracle k contain the law index.
They cannot win. They are scored so a leak is visible.

## Traps

Shuffle re-pairs an item's continuation with another item. The first frame
stays. The fitted sidecar and the InfoNCE prototypes stay as they were.
Noise adds N(0, 1) to every frame, then rescores. Zero replaces the frames
with zeros, then rescores. wrong-label is the fraction of picks equal to
k+1 (mod 5). wrong-law t1 rolls out the pick and compares it to the rollout
of k+1.

## Protocol VOID if

- clean decode of x is not exact, or the μ/σ hashes change during a seed
- a sidecar input width is not the unlabeled geometry width
- oracle t1 < 0.90, or oracle wrong-law t1 > 0.25
- mode-bit k < 0.95, shuffled mode k > 0.35, zeroed mode k > 0.35, or the mode channel kept under geometry noise < 0.95
- one-demo k < 0.80, or its zero/shuffle/noise k > 0.35
- constant-prior k > 0.35
- the no-step arm has test k > 0.35 on pooled, blind, or fresh
- plugin MI gap I(k; address) − I(k shuffled; address) on seeds 0–3 exceeds 0.10 bits
- law_scorer on seeds 0–3 is not 4003/4096 correct, or its mirror/stay collisions are not 186
- law_scorer on fresh seed 7 is not 994/1024 correct
- an eligible arm has within-isometry > 0.45 and shuffled within-isometry > 0.45
- a scored record uses seed 100
- an eligible spec contains k, is marked query-only, or carries a mode or oracle observation
- mode bits are marked eligible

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
    "distill_mlp": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "ce_softmax_prob",
      "observation": "unlabeled_concat",
      "pick": "softmax_argmax",
      "query_only": false,
      "role": "attempt"
    },
    "focal_mlp": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "ce_softmax_prob",
      "observation": "unlabeled_concat",
      "pick": "softmax_argmax",
      "query_only": false,
      "role": "attempt"
    },
    "hinge_mlp": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "ce_softmax_prob",
      "observation": "unlabeled_concat",
      "pick": "softmax_argmax",
      "query_only": false,
      "role": "attempt"
    },
    "infonce_mlp": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "cosine",
      "observation": "unlabeled_concat",
      "pick": "prototype_argmax",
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
    "no_step_ce": {
      "contains_k": false,
      "eligible": true,
      "frames": 1,
      "native_score": "ce_softmax_prob",
      "observation": "single_frame",
      "pick": "softmax_argmax",
      "query_only": false,
      "role": "ablation"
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
    "plain_ce": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "ce_softmax_prob",
      "observation": "unlabeled_concat",
      "pick": "softmax_argmax",
      "query_only": false,
      "role": "baseline"
    },
    "rebuild_residual": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "neg_sq_residual",
      "observation": "unlabeled_step",
      "pick": "argmax",
      "query_only": false,
      "role": "attempt"
    }
  },
  "features": [
    "hinge_weston_watkins_on_unlabeled_concat",
    "focal_ce_on_unlabeled_concat",
    "infonce_same_law_on_unlabeled_concat",
    "rebuild_residual_then_argmax",
    "distill_from_rebuild_fit_soft_labels",
    "plain_ce_prior_mlp",
    "law_scorer_baseline",
    "single_frame_ablation",
    "query_has_no_mode_bit",
    "query_has_no_law_id",
    "no_oracle_k_at_test",
    "lattice_frozen",
    "sidecar_only_train",
    "softmax_temperature_one",
    "adam_full_batch",
    "tie_break_lowest_index",
    "same_picks_not_a_new_win",
    "nontie_gain_required_to_beat_scorer",
    "cosine_floor_not_refit",
    "residual_floor_is_squared_distance"
  ],
  "gates": {
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_eps": 1e-08,
    "attack_salt": 11,
    "attempt_arms": [
      "hinge_mlp",
      "focal_mlp",
      "infonce_mlp",
      "rebuild_residual",
      "distill_mlp"
    ],
    "baseline_collision_n": 186,
    "baseline_fresh_k_correct": 994,
    "baseline_fresh_n": 1024,
    "baseline_k_correct": 4003,
    "baseline_n": 4096,
    "beats_plain_ce_rule": "survive_and_strict_k_on_pooled_blind_fresh_and_different_picks",
    "blind_seeds": [
      2,
      3
    ],
    "cabinet_law": 4,
    "chance": 0.2,
    "claim": "Can a harder loss on an unlabeled step recover law k better than plain CE and better than rebuild-fit s? The query has no mode bit and no law id. A single frame is not a claimed win. The same picks as s are not a new win. A gain only on the mirror/stay tie is not a new win.",
    "constant_prior_k_max": 0.35,
    "d_mu": 56,
    "d_slot": 8,
    "debug_seed_excluded": 100,
    "demo_salt": 23,
    "eligible": [
      "hinge_mlp",
      "focal_mlp",
      "infonce_mlp",
      "rebuild_residual",
      "distill_mlp",
      "plain_ce",
      "no_step_ce",
      "law_scorer"
    ],
    "emit": "law_rebuild",
    "fit_salt": {
      "distill_mlp": 14,
      "focal_mlp": 12,
      "hinge_mlp": 11,
      "infonce_mlp": 13,
      "no_step_ce": 3,
      "plain_ce": 1
    },
    "focal_gamma": 2.0,
    "fresh_seed": 7,
    "hinge": "weston_watkins",
    "hinge_margin": 1.0,
    "identity_law": 3,
    "infonce_positive": "same_law_other_training_step",
    "infonce_proj": 32,
    "infonce_temperature": 0.1,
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
      "cosine": 0.1,
      "explained_step": 0.5,
      "neg_sq_residual": 0.5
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
      "no_step_ce"
    ],
    "point_k_max": 0.35,
    "prior_ce_pooled_correct": 2432,
    "prior_ce_pooled_n": 4096,
    "query_carries_k": false,
    "query_only_claimed": false,
    "same_picks_rule": "same_prediction_hash_is_not_a_new_win",
    "score_pairs": [],
    "seeds": [
      0,
      1,
      2,
      3
    ],
    "slot_scale": 0.35,
    "softmax_temperature": 1.0,
    "test_reps": 8,
    "train": "sidecar_only",
    "train_epochs": 300,
    "train_reps": 6,
    "traj_frames": 2,
    "trap_k_max": 0.35,
    "winner_order": [
      "law_scorer",
      "plain_ce",
      "hinge_mlp",
      "focal_mlp",
      "infonce_mlp",
      "rebuild_residual",
      "distill_mlp",
      "no_step_ce"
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
