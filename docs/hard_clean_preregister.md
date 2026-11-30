# Hardness without dirtying the step — pre-registration

Written before seeds 0, 1, 2, 3 and fresh seed 7. Debug seed 100 is excluded.

gate_hash: `b0eee4b76667ce3c4b2c16a6002cc8731bab2b0db20e86e068091aee0eed0b21`

The hash is SHA-256 of the compact sorted JSON of the gate blob in code
(`gates`, `arms`, `features`, `laws`). It is not a hash of this markdown file.

## Claim

Can algorithmic hardness on a clean unlabeled step recover the law index
k better than plain cross-entropy, focal cross-entropy, and rebuild-fit s?
The query has no mode bit, no law-name label, and no oracle k. μ and σ
stay frozen. Training updates the sidecar only. When a pick exists, emit
is that law, then rebuild. k is drawn uniformly and independently of the
address (c, s). Chance is 0.20 over five laws.

The trunk is the width-64 ReLU sidecar: hidden 64, full-batch Adam,
learning rate 0.01, 300 epochs, L2 1e-4, init scale 0.02. It is not the
large EmbMiddle. The large trunk's focal count, 2018/4096 against plain
CE 2250/4096, is a citation. Those counts are not gates here.

On this sidecar the published counts, locked before this file, are plain
CE 2432/4096 and focal CE 2661/4096. Focal's published margin is 0.454,
which missed 0.50. A rerun that misses either integer count voids the
campaign. The gate does not refit the recipe to chase them.

The four attempts do not add noise to the training features and do not
put a mode bit on the query. Hard k may be a training target. Soft-s is
the rebuild-fit teacher on the clean two-frame training pair. Neither
label is a channel on the test query. Trap noise at test, N(0, 1) on
the frames, is a protocol trap. It is not a training method.

A single frame is an ablation. It is not a claimed win. The same picks
as s are not a new win. A gain that exists only on the mirror/stay tie
is not a new win.

Shared slot isometries are plus1, plus3, and mirror. Stay is the identity.
Hypernym moves the cabinet. Mirror and stay agree on slots 0 and 8. A pass
may miss those ties. Separating only residual classes is not a pass:
within-isometry accuracy has to clear 0.60, and its shuffle and noise have
to fall to 0.40 or below.

## Scores

- `hard_mine`: plain cross-entropy for 60 epochs, then each later epoch
  keeps n // 2 rows, the hardest by that row's cross-entropy. A tie in
  the cross-entropy keeps the lowest index. The gradient is the mean
  over the kept rows. The keep set is stopped. Test softmax temperature
  is 1. Probability floor 0.50.
- `curriculum`: focal cross-entropy whose gamma and loss temperature move
  with the epoch. Epochs are numbered 1 through 300. Progress is
  (epoch - 1) / 299. Gamma is 2 * progress, so the first update is
  cross-entropy and the last is focal with gamma 2. The loss temperature
  is 2 - progress, so it moves from 2 to 1. The test score stays the
  temperature-1 softmax. The schedule is not refit after the run.
  Probability floor 0.50.
- `smooth_soft_s`: the loss is mean cross-entropy to the smoothed hard
  label plus mean cross-entropy to soft-s, with no mixing weight.
  Smoothing is (1 - 0.1) * one_hot + 0.1 / 5. Soft-s is the teacher on
  the clean training pair, renormalized to sum to 1. Probability floor
  0.50.
- `tie_penalty`: plain cross-entropy plus a penalty on teacher ties.
  A tie is a training row whose two-frame rebuild-fit scores collide.
  The penalty is lambda 1 times the mean, over those rows, of the squared
  Frobenius norm of the input Jacobian of the logits, divided by the
  input width. The ReLU mask is stopped. Biases do not enter the
  Jacobian. The test pair is clean. Probability floor 0.50.
- `focal_mlp`: the published focal CE, gamma 2. Baseline, not an attempt.
  Pooled count locked at 2661/4096.
- `plain_ce`: the prior MLP cross-entropy, called through the same
  fitter, with that fitter's fit salt. Baseline. Pooled count locked
  at 2432/4096.
- `no_step_ce`: the same cross-entropy fitter on the before frame alone.
  Eligible ablation. Expected miss.
- `law_scorer`: s on the three-frame orbit. Floor 0.50. The counts below
  are locked. A mismatch voids the run. Those counts were published
  before this file.

There is no learned temperature and no feature standardization. Clearing
the native margin floor is required to SURVIVE.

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

An attempt beats plain CE when it SURVIVES, plain CE SURVIVES, its picks
differ from `plain_ce`, and its k is strictly higher on pooled, blind, and
fresh. An attempt beats focal when it SURVIVES, its picks differ from
`focal_mlp`, and its k is strictly higher on those three splits. Focal
need not itself survive: its published margin already missed the floor.
Beating a baseline does not by itself beat s, and it does not change the
winner.

If none survive, the winner is NONE and the campaign is FAIL. If some survive
and some do not, the campaign is PARTIAL. PASS only if every eligible arm
survives. The single-frame arm is eligible and is expected to miss, so a
step-specific result is PARTIAL. NONE is not a general model. PARTIAL is not
a query-only recovery and is not a new mechanism when the picks match s or
the nontie rows do not improve.

## Eligible

hard_mine, curriculum, smooth_soft_s, tie_penalty, focal_mlp, plain_ce,
no_step_ce, law_scorer.

## Not eligible

constant_prior, mode_bits, oracle_rebuild, one_demo (a pair on a fresh
address; control only). Mode bits and oracle k contain the law index.
They cannot win. They are scored so a leak is visible. Train-time input
noise is not an arm.

## Traps

Shuffle re-pairs an item's continuation with another item. The first frame
stays. The fitted sidecar stays as it was. Trap noise adds N(0, 1) to
every test frame, then rescores. Zero replaces the frames with zeros,
then rescores. wrong-label is the fraction of picks equal to k+1 (mod 5).
wrong-law t1 rolls out the pick and compares it to the rollout of k+1.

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
- plain CE on seeds 0–3 is not 2432/4096, or focal CE is not 2661/4096
- train input noise is turned on, or an eligible observation names noise or a mode bit
- the mining warmup is not 60, the keep is not half, smoothing is not 0.1, the penalty coefficient is not 1, or the curriculum ends are not gamma 2 and temperature 1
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
    "curriculum": {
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
      "role": "baseline"
    },
    "hard_mine": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "ce_softmax_prob",
      "observation": "unlabeled_concat",
      "pick": "softmax_argmax",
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
    "smooth_soft_s": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "ce_softmax_prob",
      "observation": "unlabeled_concat",
      "pick": "softmax_argmax",
      "query_only": false,
      "role": "attempt"
    },
    "tie_penalty": {
      "contains_k": false,
      "eligible": true,
      "frames": 2,
      "native_score": "ce_softmax_prob",
      "observation": "unlabeled_concat",
      "pick": "softmax_argmax",
      "query_only": false,
      "role": "attempt"
    }
  },
  "features": [
    "hard_mine_after_warmup",
    "mine_keep_half_by_row_ce",
    "mine_tie_break_lowest_index",
    "curriculum_gamma_0_to_2",
    "curriculum_loss_temperature_2_to_1",
    "test_softmax_temperature_one",
    "label_smoothing_eps_0_1",
    "unweighted_sum_with_soft_s",
    "gradient_penalty_on_teacher_ties",
    "relu_mask_stopped",
    "penalty_coefficient_one",
    "penalty_normalized_by_input_width",
    "no_train_input_noise",
    "focal_ce_on_unlabeled_concat",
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
    "sidecar_not_large_embmiddle"
  ],
  "gates": {
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_eps": 1e-08,
    "attack_salt": 11,
    "attempt_arms": [
      "hard_mine",
      "curriculum",
      "smooth_soft_s",
      "tie_penalty"
    ],
    "baseline_collision_n": 186,
    "baseline_fresh_k_correct": 994,
    "baseline_fresh_n": 1024,
    "baseline_k_correct": 4003,
    "baseline_n": 4096,
    "beats_focal_rule": "survive_and_strict_k_on_pooled_blind_fresh_and_different_picks_focal_need_not_survive",
    "beats_plain_ce_rule": "survive_and_plain_survives_and_strict_k_on_pooled_blind_fresh_and_different_picks",
    "blind_seeds": [
      2,
      3
    ],
    "cabinet_law": 4,
    "chance": 0.2,
    "cited_focal_margin": 0.454,
    "cited_large_focal_pooled_correct": 2018,
    "cited_large_plain_ce_pooled_correct": 2250,
    "cited_large_pooled_n": 4096,
    "claim": "Can hard-example mining, a gamma/temperature curriculum, label smoothing plus soft-s, or a gradient penalty on teacher ties recover law k from a clean unlabeled step better than plain CE, focal CE, and rebuild-fit s? The query has no mode bit and no law id. Training does not add input noise. A single frame is not a claimed win. The same picks as s are not a new win. A gain only on the mirror/stay tie is not a new win.",
    "constant_prior_k_max": 0.35,
    "curriculum_gamma_end": 2.0,
    "curriculum_gamma_schedule": "gamma_end * (epoch - 1) / (epochs - 1)",
    "curriculum_temperature_end": 1.0,
    "curriculum_temperature_schedule": "start + (end - start) * (epoch - 1) / (epochs - 1)",
    "curriculum_temperature_start": 2.0,
    "curriculum_where": "inside the loss only",
    "d_mu": 56,
    "d_slot": 8,
    "debug_seed_excluded": 100,
    "demo_salt": 23,
    "eligible": [
      "hard_mine",
      "curriculum",
      "smooth_soft_s",
      "tie_penalty",
      "focal_mlp",
      "plain_ce",
      "no_step_ce",
      "law_scorer"
    ],
    "emit": "law_rebuild",
    "fit_salt": {
      "curriculum": 32,
      "focal_mlp": 12,
      "hard_mine": 31,
      "no_step_ce": 3,
      "plain_ce": 1,
      "smooth_soft_s": 33,
      "tie_penalty": 34
    },
    "focal_gamma": 2.0,
    "focal_pooled_correct": 2661,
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
    "label_smooth": "(1 - eps) * one_hot + eps / n_laws",
    "label_smooth_eps": 0.1,
    "linear_lr": 0.05,
    "margin_floors": {
      "ce_softmax_prob": 0.5,
      "explained_step": 0.5
    },
    "mi_gap_max": 0.1,
    "mine_keep_fraction": 0.5,
    "mine_keep_rule": "n // 2 after warmup, rank by row CE, lowest index on a CE tie",
    "mine_warmup_epochs": 60,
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
    "smooth_soft_mix": "unweighted_sum",
    "softmax_temperature": 1.0,
    "teacher": "rebuild_fit_on_clean_two_frame_train_pair",
    "test_reps": 8,
    "tie_penalty_lambda": 1.0,
    "tie_penalty_mask": "stopped_relu",
    "tie_penalty_norm": "mean_squared_frobenius_over_input_width",
    "tie_penalty_where": "teacher_collision_rows_on_the_two_frame_training_pair",
    "train": "sidecar_only",
    "train_epochs": 300,
    "train_input_noise": false,
    "train_reps": 6,
    "traj_frames": 2,
    "trap_k_max": 0.35,
    "trunk": "sidecar_mlp_hidden_64",
    "winner_order": [
      "law_scorer",
      "plain_ce",
      "focal_mlp",
      "hard_mine",
      "curriculum",
      "smooth_soft_s",
      "tie_penalty",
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
