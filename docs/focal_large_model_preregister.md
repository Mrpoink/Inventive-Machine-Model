# Focal loss on the large EmbMiddle — pre-registration

Written before seeds 0, 1, 2, 3 and fresh seed 7. Debug seed 100 is excluded.

gate_hash: `3c368af77d8c3d2a301a8463f5b62527801e9424ff0d871742271617e06740e3`

The hash is SHA-256 of the compact sorted JSON of the gate blob in code
(`gates`, `arms`, `features`, `laws`). It is not a hash of this markdown file.

## Claim

Does focal cross-entropy on the large EmbMiddle recover the law index k from
an unlabeled step better than plain cross-entropy on that same trunk, and
better than rebuild-fit s? The query has no mode bit, no law-name label, and
no oracle k. μ and σ stay frozen. Training updates the readout only. k is
drawn uniformly and independently of the address. Chance is 0.20 over five laws.

The trunk is the scale-bakeoff large point: frame dimension 256, two GELU
hidden layers of width 1024. That is EmbMiddle(d=256, hidden=1024), 1,575,168
parameters on a map from d to d. The step readout uses the same depth and
hidden width on concat(before, after), with a 5-way head (1,580,037
parameters). The one-frame ablation uses the same depth and hidden width on
the before frame (1,317,893 parameters). The public fair stack is the same
family at d=64, hidden=256. This run is the large rung, not that fair point,
and not the width-64 sidecar.

The optimizer is the public EmbMiddle recipe: AdamW, learning rate 0.002,
weight decay 0.01, batch 128, 20 epochs. Initialization is the PyTorch Linear
uniform. There is no learned temperature. The pick is the mode of the
temperature-1 softmax. The probability floor is 0.50. Torch is not used; the
numpy implementation matches those hyperparameters and that initialization.

Training may use k as the focal or plain CE target. That label is not a
channel on the test query. A single frame is an ablation. It is not a claimed
win. The same picks as s are not a new win. A gain that exists only on the
mirror/stay tie is not a new win.

The address process matches the geometry-cue campaign: 24 train cabinets,
8 held cabinets, 16 slots, train reps 6, test reps 8. Rebuild-fit s on that
process is locked at 4003/4096 on seeds 0–3, 186 mirror/stay collisions, and
994/1024 on fresh seed 7. A mismatch voids the run. Those counts were
published before this file. The tiny sidecar's plain CE (2432/4096) and focal
CE (2661/4096, margin 0.454) are citations. They are not gates on this trunk.

Shared slot isometries are plus1, plus3, and mirror. Stay is the identity.
Hypernym moves the cabinet. Mirror and stay agree on slots 0 and 8.

## What a pass is

An eligible arm SURVIVES only when pooled seeds 0–3, blind seeds 2–3, and
fresh seed 7 all clear k≥0.50, t1≥0.50, t4≥0.40, wrong-law t1≤0.25,
wrong-label k≤0.25, zero/shuffle/noise k≤0.35, within-isometry ≥0.60, and
within-isometry shuffle and noise ≤0.40, and the native margin floor.

Winner is the surviving eligible arm with the highest pooled k, except that a
survivor which does not beat rebuild-fit does not outrank law_scorer when the
scorer also survives. An attempt beats plain CE when it SURVIVES, its picks
differ from plain_ce, and its k is strictly higher on pooled, blind, and fresh.
Beating plain CE does not by itself beat s.

If none survive, the winner is NONE and the campaign is FAIL. If some survive
and some do not, the campaign is PARTIAL. The single-frame arm is eligible and
is expected to miss, so a step-specific result is PARTIAL. NONE is not a
general model. Query-only open-k is not claimed.

## Eligible

focal_emb, plain_ce, no_step_ce, law_scorer.

## Not eligible

constant_prior, mode_bits, oracle_rebuild, one_demo. Mode bits and oracle k
contain the law index. They cannot win. They are scored so a leak is visible.

## Protocol VOID if

- clean decode of x is not exact, or the μ/σ hashes change during a seed
- a readout input width is not the unlabeled geometry width
- the step head is not 1,580,037 parameters, the point head is not 1,317,893,
  or the reference EmbMiddle count is not 1,575,168
- oracle t1 < 0.90, or oracle wrong-law t1 > 0.25
- mode-bit k < 0.95, shuffled mode k > 0.35, zeroed mode k > 0.35, or the mode
  channel kept under the recorded noise slot < 0.95
- one-demo k < 0.80, or its zero/shuffle/noise k > 0.35
- constant-prior k > 0.35
- the no-step arm has test k > 0.35 on pooled, blind, or fresh
- plugin MI gap on seeds 0–3 exceeds 0.10 bits
- law_scorer on seeds 0–3 is not 4003/4096, or its mirror/stay collisions are not 186
- law_scorer on fresh seed 7 is not 994/1024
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
    "focal_emb": {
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
    }
  },
  "features": [
    "focal_ce_on_unlabeled_concat",
    "plain_ce_on_same_embmiddle_trunk",
    "law_scorer_baseline",
    "single_frame_ablation",
    "embmiddle_large_d256_hidden1024",
    "public_adamw_lr_2e-3_wd_0.01_batch_128",
    "query_has_no_mode_bit",
    "query_has_no_law_id",
    "no_oracle_k_at_test",
    "lattice_frozen",
    "sidecar_only_train",
    "softmax_temperature_one",
    "tie_break_lowest_index",
    "same_picks_not_a_new_win",
    "nontie_gain_required_to_beat_scorer"
  ],
  "gates": {
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_eps": 1e-08,
    "attack_salt": 11,
    "attempt_arms": [
      "focal_emb"
    ],
    "baseline_collision_n": 186,
    "baseline_fresh_k_correct": 994,
    "baseline_fresh_n": 1024,
    "baseline_k_correct": 4003,
    "baseline_n": 4096,
    "batch_size": 128,
    "beats_plain_ce_rule": "survive_and_strict_k_on_pooled_blind_fresh_and_different_picks",
    "blind_seeds": [
      2,
      3
    ],
    "cabinet_law": 4,
    "chance": 0.2,
    "claim": "Does focal CE on the large EmbMiddle (d=256, hidden=1024) recover law k from an unlabeled step better than plain CE on that same trunk and better than rebuild-fit s? The query has no mode bit and no law id. A single frame is not a claimed win. The same picks as s are not a new win. A gain only on the mirror/stay tie is not a new win.",
    "classifier_point_params": 1317893,
    "classifier_step_params": 1580037,
    "constant_prior_k_max": 0.35,
    "d_mu": 248,
    "d_slot": 8,
    "debug_seed_excluded": 100,
    "demo_salt": 23,
    "dtype": "float64",
    "eligible": [
      "focal_emb",
      "plain_ce",
      "no_step_ce",
      "law_scorer"
    ],
    "embmiddle_reference_params": 1575168,
    "emit": "law_rebuild",
    "fit_salt": {
      "focal_emb": 12,
      "no_step_ce": 3,
      "plain_ce": 1
    },
    "focal_gamma": 2.0,
    "frame_d": 256,
    "fresh_seed": 7,
    "geom_hidden": 1024,
    "identity_law": 3,
    "init": "pytorch_linear_kaiming_uniform",
    "init_salt": 41,
    "iso_laws": [
      0,
      1,
      2
    ],
    "k_sampling": "uniform_independent_of_address",
    "lr": 0.002,
    "margin_floors": {
      "ce_softmax_prob": 0.5,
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
    "optimizer": "adamw",
    "oracle_t1_min": 0.9,
    "oracle_wrong_t1_max": 0.25,
    "point_arms": [
      "no_step_ce"
    ],
    "point_k_max": 0.35,
    "public_fair_d": 64,
    "public_fair_hidden": 256,
    "query_carries_k": false,
    "query_only_claimed": false,
    "same_picks_rule": "same_prediction_hash_is_not_a_new_win",
    "scale_point": "large",
    "seeds": [
      0,
      1,
      2,
      3
    ],
    "slot_scale": 0.35,
    "softmax_temperature": 1.0,
    "test_reps": 8,
    "tiny_focal_margin": 0.454,
    "tiny_focal_pooled_correct": 2661,
    "tiny_focal_pooled_n": 4096,
    "tiny_plain_ce_pooled_correct": 2432,
    "tiny_plain_ce_pooled_n": 4096,
    "train": "sidecar_only",
    "train_epochs": 20,
    "train_reps": 6,
    "traj_frames": 2,
    "trap_k_max": 0.35,
    "weight_decay": 0.01,
    "winner_order": [
      "law_scorer",
      "plain_ce",
      "focal_emb",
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
