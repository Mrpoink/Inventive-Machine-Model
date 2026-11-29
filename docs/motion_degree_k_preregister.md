# Motion degree (continuous) — pre-registration

Written before seeds 0, 1, 2, 3 and fresh seed 7. Debug seed 100 is excluded.

gate_hash: `a2de7dcd8414d05f051fa959fc933685973524afe4d5a7deff2a40f129ab7d90`

The hash is SHA-256 of the compact sorted JSON of the gate blob in code
(`gates`, `arms`, `degree`, `laws`). It is not a hash of this markdown file.

## Claim

A continuous degree of motion, read from an unlabeled step, is offered as a
law decision in place of a discrete law index. Map the degree to a law for
scoring, and report the continuous error. Softmax and argmax are two picks
from one score array. The discrete rebuild-fit scorer is the baseline. It is
not eligible to win. A step-free query is the chance control.

No mode bit is an arm or a feature. No law-name label is attached to the
query. The canonical degree is not fit on k. No eligible arm receives oracle
k. μ and σ stay frozen. k is drawn uniformly and independently of the address
(c, s). Chance is 0.20 over five laws.

## Degree

Decode the frames, then rebuild those addresses. A single frame has degree 0.
Each edge contributes a scalar Euclidean chord and a signed pair: slot step
divided by half the ring, and the raw signed cabinet step. The item's degree
is the mean of its edges. Three frames of one law are two copies of the same
step, so the mean is the one-step degree.

Each law's canonical degree is the mean of that degree over every slot of
cabinet 0. It is a property of the bank. It is not estimated from labeled rows.

The soft score is the negative squared error between the observed degree and
each canonical degree. Argmax, lowest index on a tie. Softmax is one seeded
draw at temperature 1. It is not a second signal. Scalar and signed are two
parameterizations. Each has an argmax arm and a softmax arm, and the pair
shares one score array.

Continuous MAE is the mean absolute error of the observed degree against the
true law's canonical degree. It is reported. It is not a pass. A low MAE can
sit next to a flat surface and a worse k than discrete rebuild. Mirror is not
a constant degree: its slot step depends on the start slot, and on slot 0 it
shares stay's chord and stay's signed origin.

## What a pass is

An eligible arm SURVIVES only when pooled seeds 0–3, blind seeds 2–3, and
fresh seed 7 all clear k≥0.50, t1≥0.50, t4≥0.40, wrong-law t1≤0.25,
wrong-label k≤0.25, zero/shuffle/noise k≤0.35, within-isometry ≥0.60,
within-isometry shuffle and noise ≤0.40, and the margin floor.

The margin is the mean gap between the best score and the runner-up.

- `neg_sq_degree` is negative squared error of the degree. Floor 0.50. On this scale, 0.50 is wider than one slot step and narrower than one cabinet step. A surface that separates only the cabinet move is flat.
- `explained_step` is the fraction of observed steps a candidate law rebuilds. Floor 0.50. This is the baseline's score. The baseline is not eligible.

If the margin is below the floor, the arm is FALSIFIED even when argmax
accuracy is above chance. Softmax and argmax that share a flat array are
falsified for that reason.

The same three splits must also have k at least the discrete baseline's k on
that split. A tie is allowed (`worse_than_discrete_tol` is 0). Worse than
discrete is FALSIFIED. The baseline cannot be the winner.

Within-isometry above 0.45 while the shuffled degree stays above 0.45 is VOID.

Winner is the surviving eligible arm with the highest pooled k. Ties follow
`winner_order`. If none survive, the winner is NONE and the campaign is FAIL.
If some survive and some do not, the campaign is PARTIAL. PASS only if every
eligible arm survives. NONE is not a general model. Continuous MAE does not
change that.

## Eligible

scalar_degree_argmax, scalar_degree_softmax, signed_degree_argmax,
signed_degree_softmax.

## Not eligible

discrete_rebuild (baseline), query_only (one frame, degree 0), oracle_rebuild
(banned protocol check that the true law rolls out). Mode bits are not an arm.

## Traps

Shuffle re-pairs later frames with another item. The first frame stays. Zero
replaces the frames with zeros, then the degree is read again. Noise adds
N(0, 1) to every frame coordinate, then the degree is read from the decoded
addresses. wrong-label is the fraction of picks equal to k+1 (mod 5).
wrong-law t1 rolls out the pick and compares it to the rollout of k+1.

## Protocol VOID if

- clean decode of x is not exact, or the μ/σ hashes change during a seed
- oracle t1 < 0.90, or oracle wrong-law t1 > 0.25
- query-only k > 0.35 on pooled, blind, or fresh
- the discrete baseline misses an open gate or its margin floor
- the discrete baseline reports no mirror/stay score collision on seeds 0–3
- scalar softmax and argmax score hashes differ, or the signed pair differs
- the scalar score hash equals the signed score hash
- plugin MI gap I(k; address) − I(k shuffled; address) on seeds 0–3 exceeds 0.10 bits
- an eligible arm has within-isometry > 0.45 and shuffled within-isometry > 0.45
- a scored record uses seed 100
- an eligible spec contains k, is marked query-only, or carries a mode or oracle observation
- an arm named mode_bits exists, or any observation name contains "mode"

## Prior

Soft mix over laws and ring-delta snap failed in the law-theory bake-off
(k ≈ 0.20). Discrete rebuild of an unlabeled step passed in the geometry-cue
campaign (k ≈ 0.977, with the known mirror/stay tie). This file does not
reopen either result. It asks whether a continuous degree replaces that scorer.

## Gate blob

```json
{
  "arms": {
    "discrete_rebuild": {
      "contains_k": false,
      "eligible": false,
      "family": "discrete",
      "frames": 3,
      "native_score": "explained_step",
      "observation": "law_orbit_frames",
      "pick": "argmax",
      "query_only": false,
      "role": "baseline"
    },
    "oracle_rebuild": {
      "contains_k": true,
      "eligible": false,
      "family": "oracle",
      "frames": 0,
      "native_score": "none",
      "observation": "oracle_k",
      "pick": "oracle",
      "query_only": false,
      "role": "banned_control"
    },
    "query_only": {
      "contains_k": false,
      "eligible": false,
      "family": "scalar",
      "frames": 1,
      "native_score": "neg_sq_degree",
      "observation": "no_step",
      "pick": "argmax",
      "query_only": true,
      "role": "chance_control"
    },
    "scalar_degree_argmax": {
      "contains_k": false,
      "eligible": true,
      "family": "scalar",
      "frames": 3,
      "native_score": "neg_sq_degree",
      "observation": "unlabeled_step_degree",
      "pick": "argmax",
      "query_only": false,
      "role": "attempt"
    },
    "scalar_degree_softmax": {
      "contains_k": false,
      "eligible": true,
      "family": "scalar",
      "frames": 3,
      "native_score": "neg_sq_degree",
      "observation": "unlabeled_step_degree",
      "pick": "softmax",
      "query_only": false,
      "role": "attempt"
    },
    "signed_degree_argmax": {
      "contains_k": false,
      "eligible": true,
      "family": "signed",
      "frames": 3,
      "native_score": "neg_sq_degree",
      "observation": "unlabeled_step_degree",
      "pick": "argmax",
      "query_only": false,
      "role": "attempt"
    },
    "signed_degree_softmax": {
      "contains_k": false,
      "eligible": true,
      "family": "signed",
      "frames": 3,
      "native_score": "neg_sq_degree",
      "observation": "unlabeled_step_degree",
      "pick": "softmax",
      "query_only": false,
      "role": "attempt"
    }
  },
  "degree": {
    "canonical": "unweighted_mean_over_slots_of_cabinet_0",
    "fit_on_k": false,
    "mae_is_a_pass": false,
    "one_frame": "zero_degree",
    "scalar": "mean_euclidean_chord_of_decoded_rebuilds",
    "score": "neg_squared_error",
    "signed_cabinet": "mean_signed_cabinet_step",
    "signed_slot": "mean_signed_slot_step_div_half_ring"
  },
  "gates": {
    "attack_salt": 11,
    "baseline_arm": "discrete_rebuild",
    "blind_seeds": [
      2,
      3
    ],
    "cabinet_law": 4,
    "campaign": "motion_degree_k",
    "canonical_cabinet": 0,
    "chance": 0.2,
    "claim": "A continuous degree of an unlabeled step does not replace discrete rebuild unless it clears the same open gates, clears a margin floor, and is not worse than the discrete baseline. No mode bit, no fit on k, no oracle k in an eligible arm. Continuous MAE is not a pass.",
    "d_mu": 56,
    "d_slot": 8,
    "debug_seed_excluded": 100,
    "eligible": [
      "scalar_degree_argmax",
      "scalar_degree_softmax",
      "signed_degree_argmax",
      "signed_degree_softmax"
    ],
    "emit": "law_rebuild",
    "fit_on_k": false,
    "fresh_seed": 7,
    "identity_law": 3,
    "iso_laws": [
      0,
      1,
      2
    ],
    "k_sampling": "uniform_independent_of_address",
    "mae_is_a_pass": false,
    "margin_floors": {
      "explained_step": 0.5,
      "neg_sq_degree": 0.5
    },
    "mi_gap_max": 0.1,
    "mode_bits_banned": true,
    "mu_sigma": "frozen",
    "n_held_cab": 8,
    "n_laws": 5,
    "n_mi_shuffles": 20,
    "n_slots": 16,
    "n_train_cab": 24,
    "n_views": 3,
    "noise_rng_salt": 1011,
    "noise_streams": {
      "orbit": 0
    },
    "noise_trap_std": 1.0,
    "open_k_min": 0.5,
    "open_t1_min": 0.5,
    "open_t4_min": 0.4,
    "oracle_t1_min": 0.9,
    "oracle_wrong_t1_max": 0.25,
    "query_arm": "query_only",
    "query_k_max": 0.35,
    "seeds": [
      0,
      1,
      2,
      3
    ],
    "slot_scale": 0.35,
    "softmax_salt": 17,
    "softmax_streams": {
      "scalar": 0,
      "signed": 1
    },
    "softmax_temperature": 1.0,
    "test_reps": 8,
    "train_reps": 6,
    "trap_k_max": 0.35,
    "winner_order": [
      "scalar_degree_argmax",
      "signed_degree_argmax",
      "scalar_degree_softmax",
      "signed_degree_softmax"
    ],
    "within_iso_fail_max": 0.45,
    "within_iso_pass_min": 0.6,
    "within_iso_trap_max": 0.4,
    "worse_than_discrete_tol": 0.0,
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
