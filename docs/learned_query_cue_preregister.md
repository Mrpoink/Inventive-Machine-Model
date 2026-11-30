---
cursor:
  subagentId: "bc-ed386f54-1849-5b1a-a4eb-9fb26557e4d0"
---

# Learned query cue — pre-registration

Written 2026-11-30, 2:35pm America/Indianapolis, before seeds 0, 1, 2, 3, and 7. Debug seed 100 is excluded.

gate_hash: `3f2a3d292edadb5ae6665ee9b9d833b45bdd16d3ef61f41dd6adaaf299efb4d0`

The hash is SHA-256 of the compact sorted JSON of the gate blob. It is not a hash of this file. Package: `python/imm_learned_query_cue/`. The package is new. It does not import earlier experiment code, the planted-tag chooser, the distill head, the decompose features, residual or energy terms, or an old sidecar. Authoring model for this package: Grok 4.7. A later check is reserved for a different model.

## What this asks

Can a writer, trained on step pairs and on demos of the same law, put a mark on the query that a query-only chooser can read on cabinets it never trained on?

The mark is not a planted direction. There is no table of law vectors, and nothing at test multiplies a true-k direction into the query. The writer input at test is the query x and the frozen weights. The chooser reads the marked query x + mark. It does not see an after-frame, a mode bit, a demo, or the law index.

## World

Fresh lattice, reimplemented in this package.

- 32 orthonormal cabinets in 32 dimensions. Train is 0–23. Held-out is 24–31. A linear function of the cabinet block cannot carry a train memory onto a held-out cabinet, because those blocks are orthogonal.
- 16 slots on a circle, four frequencies of cos and sin, each slot vector unit length. The query is the cabinet vector stacked with the slot vector. That is 40 coordinates.
- Five laws: plus1, plus3, mirror, stay, and cabinet. Cabinet sends the cabinet index forward by 9, mod 32. The after-frame is the exact image of the law. No noise.
- Canonical world, the one that decides the verdict: k is uniform on the five laws and independent of the cabinet and the slot.
- Train rows: 24 cabinets × 16 slots × 4 reps = 1536. Test rows: 8 × 16 × 4 = 512 per seed. Pooled N = 2560.

## How the mark is trained

On each training row the loss sees the law index that generated that row's pair. That index is a label. It is not a feature of the query.

Two other training rows with the same label supply the demos. Each demo is the step y − x of that other row. A small encoder reads the two steps and emits a target mark. A linear head on that target is trained to name the law, so the target is pressured to carry it. The query writer, which sees only x, is trained to match the target. The target is stop-gradient: the match loss does not teach the encoder to collapse toward whatever the writer can represent.

The chooser is linear. Its input is x + α mark, with α = 1 for the eligible arm. The chooser and the writer are trained with cross-entropy against the pair's law. Full-batch Adam, 500 steps, learning rate 0.02, weight decay 1e-4 inside the gradient, float64. The chooser starts at zero. The writer and the encoder start at Gaussian scale 0.02. No early stop and no second eligible model.

At test the encoder is not called. Demos are not built. The after-frame is not read. The mark is the writer applied to x. Ties in the argmax take the lowest law index.

## Eligible arm

`learned_writer` on the canonical held-out cabinets.

## Controls

These cannot win.

- `no_writer`. Same linear chooser on raw x. No mark.
- `shuffled`. Same writer and chooser, but the training labels are permuted, and the demos are grouped by the permuted label. Scored against the true law.
- `alpha0`. Same losses, but the chooser sees x + 0·mark both in training and at test. The writer still matches the demo target.
- `mark_dropped`. The eligible weights, with the mark multiplied by 0 only at test.
- Constant prior: always the most common training law.

Coupled world, not eligible: the same writer, with k fixed to slot mod 5. The slot is inside x, so a cue really is in the query. This only checks that the trainer can fit when the information is there. It does not close the canonical hole.

## SURVIVE

SURVIVE requires every line below, and no void line. Chance is 0.20.

- Each seed in {0, 1, 2, 3, 7}: held-out accuracy at least 0.30
- Pooled held-out accuracy at least 0.35
- Pooled Wilson 95% lower bound at least 0.30
- Pooled mean probability margin at least 0.05

The margin on a row is the probability of the chosen law minus the best other probability. If those lines miss and nothing voids, the verdict is FAIL.

## Voids

A void means the number is not evidence. A voided control cannot become the winner.

- `no_writer`, `shuffled`, `alpha0`, and `mark_dropped`: pooled accuracy at most 0.28, and each seed at most 0.32
- Constant prior: each seed at most 0.30
- Each law's share of the train rows, and of the test rows, in both worlds, stays inside [0.12, 0.28]
- Mutual-information gap of k with cabinet, and of k with slot, on canonical train and canonical test, at most 0.05 bits above a 20-shuffle mean
- The stored after-frame matches the law image to 1e-8
- Calling the writer twice on the same query moves the logits by at most 1e-8
- Dropping the mark at test matches a chooser that never saw the mark, to 1e-8
- The demo-encoder head, on the canonical writer, names the training law at least 0.80 on every seed. Below that, the step pairs were not readable and the writer was not given a real target
- Coupled writer: pooled accuracy at least 0.85, and every seed at least 0.80. Below that, the harness did not fit a cue that is actually in the query
- A second fit of canonical seed 0 must hash to the same weights. A mismatch voids the run

The eval functions take the query, the weights, and the scalar α. They do not take a law index, an after-frame, or a demo.

## What I expect

I expect FAIL, near 0.20. The writer is a function of x. In the canonical world the law is drawn without looking at x, so no function of x carries it. Training on demos and on the pair's label cannot put that label back into a new cabinet's query. The orthogonal cabinet bank is there so a memory of the training cabinets has nowhere to land.

Seed 100 was smoked once, before this file was finished, to check the gradients and the harness. It is not in the pool. On that smoke the canonical writer was 93/512, the demo head was about 0.995, and the coupled writer was 512/512. The thresholds above were already in `gate.json` and were not edited after that look. Seeds 0, 1, 2, 3, and 7 have not been fit.

A SURVIVE would mean the held-out query really carried the law, without a planted true-k direction. I do not expect that. If it happens, the controls have to stay quiet, or the run is void.

## Gate blob

```json
{
  "alpha_eligible": 1.0,
  "alpha_null": 0.0,
  "argmax_ties": "lowest_index",
  "campaign": "learned-query-cue",
  "chance": 0.2,
  "coupled": {
    "k_rule": "slot_mod_n_laws",
    "writer_pooled_min": 0.85,
    "writer_seed_min": 0.8
  },
  "d_mu": 32,
  "d_slot": 8,
  "debug_seed_excluded": 100,
  "demo_head_train_min": 0.8,
  "eligible": ["learned_writer"],
  "forbidden_at_eligible_eval": [
    "after_frame",
    "mode_bits",
    "icl_demos",
    "true_k_direction"
  ],
  "k_sampling_canonical": "uniform_independent_of_address",
  "law_names": ["plus1", "plus3", "mirror", "stay", "cabinet"],
  "loss": {
    "ce": 1.0,
    "demo_ce": 1.0,
    "match": 0.5
  },
  "n_demos": 2,
  "n_held_cab": 8,
  "n_laws": 5,
  "n_slots": 16,
  "n_train_cab": 24,
  "observation_eval": "marked_query_only",
  "opt": {
    "batch": "full",
    "beta1": 0.9,
    "beta2": 0.999,
    "dtype": "float64",
    "eps": 1e-8,
    "hidden": 64,
    "init": "writer_normal_0.02_chooser_zeros",
    "init_scale": 0.02,
    "lr": 0.02,
    "name": "adam",
    "steps": 500,
    "weight_decay": 0.0001,
    "weight_decay_mode": "coupled_in_gradient"
  },
  "parent_shift": 9,
  "rng_offset": {
    "bank": 11,
    "demos": 1303,
    "init": 1707,
    "mi_test": 1606,
    "mi_test_slot": 1617,
    "mi_train": 1505,
    "mi_train_slot": 1517,
    "shuffle": 1404,
    "test_rows": 1202,
    "train_rows": 1101
  },
  "seeds": [0, 1, 2, 3, 7],
  "split": "cabinets_0_to_23_train_24_to_31_held",
  "survive": {
    "per_seed_accuracy_min": 0.3,
    "pooled_accuracy_min": 0.35,
    "pooled_mean_margin_min": 0.05,
    "pooled_wilson_low_min": 0.3,
    "wilson_z": 1.959963984540054
  },
  "test_reps": 4,
  "train_reps": 4,
  "void_if": {
    "alpha0_pooled_max": 0.28,
    "alpha0_seed_max": 0.32,
    "class_fraction_max": 0.28,
    "class_fraction_min": 0.12,
    "constant_prior_seed_max": 0.3,
    "invariance_max_abs": 1e-8,
    "mark_dropped_logit_gap_max": 1e-8,
    "mark_dropped_pooled_max": 0.28,
    "mark_dropped_seed_max": 0.32,
    "mi_gap_max_bits": 0.05,
    "mi_shuffles": 20,
    "no_writer_pooled_max": 0.28,
    "no_writer_seed_max": 0.32,
    "pair_rebuild_max_abs": 1e-8,
    "shuffled_pooled_max": 0.28,
    "shuffled_seed_max": 0.32
  },
  "writer_input": "x_only",
  "y": "exact_law_image"
}
```
