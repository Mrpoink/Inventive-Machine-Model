---
cursor:
  subagentId: "bc-f91589e8-74ed-5dbe-a20d-f566225a2b8f"
---

# Query-cue decompose — pre-registration

Written Monday Nov 30, 2026, about 8:25 AM EST, before seeds 0–3 and fresh seed 7 were run. Only debug seed 100 has been run, and it is excluded from scoring.

gate_hash: `e3454fae89e5cfbba3458179e577cc6f2b7e200f3237531673c55c3e6cd4645c`

Code at commit `0155f2e0c543491a7e4fdd6a8d4e9f2bd324ba9a`, branch `cursor/query-cue-decompose-2b8f`, package `python/imm_query_cue_decompose/`. The package is new. It does not import earlier experiment code, scorers, sidecars, residual or energy terms, the law scorer, mode bits, or demos. Only numpy.

## The question

Can a chooser pick law k from the query x alone, if it first breaks x into law-shaped pieces? Nothing else is shown at test: no after-state y, no mode bits, no demos.

## The world

x = [μ_c ; σ_s]. μ is a 32-cabinet orthonormal bank in 56 dimensions. σ is a 16-slot circle in 8 dimensions. The bank holds five laws: plus1, plus3, mirror, stay, and hypernym (next cabinet). Emit is the law, then rebuild. Choosers train on cabinets 0–23 and are scored on held-out cabinets 24–31.

There are two worlds. They share the lattice and the laws and differ only in how k is drawn.

- **Canonical (primary).** k is uniform over the five laws and independent of the address. This is the open hole as earlier runs defined it.
- **Cued (positive control).** About half the lattice points are in the vocabulary. A law is asked only if its jump moves and lands on a vocabulary point. Stay is asked only where nothing lands. k is uniform over the askable laws.

## Arms

Eligible attempts. All read x and the frozen lattice, nothing else.

1. **law_axis_projection.** For each law, take the top 4 principal directions of its displacement over the training vocabulary. Project x onto them. Add the size of that law's step at x and x·step. 30 features.
2. **neighbor_jump.** Snap x to the nearest vocabulary point. For each law, check whether the jump lands in the vocabulary, whether it moves, and how full the target cabinet is. Add the source cabinet's fill. 16 features. This uses the bank's own law definitions to look one step out. It never sees the gold after-state.
3. **decompose_both.** Both feature sets, concatenated.

Each feeds the same chooser: one hidden layer of 64, softmax over five laws, Adam, 40 epochs, trained on query-only features and gold k.

Reference arms (not eligible): raw_x (same chooser on raw x), constant_prior (majority train law), bayes_ceiling (the true posterior over k given the address, which is the best any function of x can do), and oracle_rebuild (gold k, then law and rebuild).

Traps, per chooser arm: test features shuffled across rows, features zeroed, chooser retrained on shuffled labels, and (for arms with neighbor features) features read off a different seed's vocabulary.

## Gate — canonical world (this decides the verdict)

The gate is query-only k accuracy against chance (0.20). An eligible arm passes only if pooled seeds 0–3 and fresh seed 7 both show:

- k ≥ 0.30
- Wilson 95% lower bound on k above 0.20
- every trap at k ≤ 0.25
- k no more than 0.03 above the Bayes ceiling (higher than that is a leak, and the run is VOID)

Winner is the passing eligible arm with the highest pooled k. If none pass, the winner is NONE and the verdict is FAIL.

## Positive control — cued world (does not decide the verdict)

An arm SURVIVES if pooled and fresh both show k at least 0.10 above the constant prior, at least 75% of the gap from constant prior to Bayes ceiling closed, every trap no more than 0.05 above the constant prior, and k no more than 0.03 above Bayes. Otherwise it is FALSIFIED. A survive here says the features can read a cue that is really in the query. It does not close the canonical hole.

## VOID if

- clean decode of x or of the gold target is not exact
- oracle t1 is below 1.0
- canonical constant prior is above 0.25
- canonical MI gap, plug-in I(k; address) minus its shuffled mean, is above 0.05 bits
- an eligible arm beats the canonical Bayes ceiling by more than 0.03

## What I expect, said plainly

In the canonical world k is drawn without looking at x, so I(k; x) = 0 and the Bayes ceiling is 0.20. Every feature here is a function of x, so I expect all three arms near 0.20 and a **FAIL**. That would be the same wall the earlier runs hit, now reached with different features.

In the cued world I expect neighbor_jump and decompose_both to come close to the Bayes ceiling. I expect law_axis_projection to stay near the constant prior, since projections do not know which points are in the vocabulary. I expect raw_x to stay near the prior on held-out cabinets, since new cabinets are new orthogonal directions.

If the positive control fails for neighbor_jump, the canonical null says less than it seems to. I will say so.

## Gate blob

```json
{"arms":{"bayes_ceiling":{"eligible":false,"family":"posterior over k given the address under the data generator; best any f(x) can do","observation":"x plus the true generator","role":"ceiling"},"constant_prior":{"eligible":false,"family":"majority train label","observation":"none","role":"chance_control"},"decompose_both":{"eligible":true,"family":"law_axis_projection and neighbor_jump features concatenated","observation":"x","role":"attempt"},"law_axis_projection":{"eligible":true,"family":"project x onto each law's principal action subspace, plus action norm and x\u00b7action","observation":"x","role":"attempt"},"neighbor_jump":{"eligible":true,"family":"decode x on the vocabulary, then per law: does the jump land in the vocabulary, does it move, target-cabinet fill","observation":"x","role":"attempt"},"oracle_rebuild":{"eligible":false,"family":"gold k, then law and rebuild","observation":"gold k","role":"protocol_control"},"raw_x":{"eligible":false,"family":"same chooser on raw x, no decomposition","observation":"x","role":"baseline"}},"gates":{"axis_rank":4,"batch":256,"bayes_slack":0.03,"canonical_ask_rule":"k uniform over all five laws, independent of the address","chance_canonical":0.2,"constant_prior_canonical_max":0.25,"cued_ask_rule":"k uniform over moving laws whose jump lands in the vocabulary; stay only if none land","cued_min_slots_per_cab":4,"cued_occupancy":0.5,"d_mu":56,"d_slot":8,"debug_seed_excluded":100,"epochs":40,"eval_split":"held_out_cabinets","fresh_seed":7,"hidden":64,"law_names":["plus1","plus3","mirror","stay","hypernym"],"lr":0.003,"mi_gap_max_bits":0.05,"n_held_cab":8,"n_laws":5,"n_mi_shuffles":20,"n_slots":16,"n_train_cab":24,"oracle_t1_min":1.0,"path_steps":4,"primary_k_min":0.3,"primary_trap_k_max":0.25,"primary_wilson_lower_gt":0.2,"primary_world":"canonical","secondary_bayes_lift_fraction_min":0.75,"secondary_lift_over_prior_min":0.1,"secondary_trap_over_prior_max":0.05,"secondary_world":"cued","seeds":[0,1,2,3],"slot_scale":0.35,"test_reps":8,"test_time_inputs":"x only; no after-state y, no mode bits, no demos","train_reps":6,"trap_salt":11,"weight_decay":0.0001,"wrong_vocab_salt":1000}}
```

## Note on debug seed 100

The first debug pass let stay be askable everywhere in the cued world. That made "always guess stay" land exactly on the Bayes ceiling, so the control could not show anything. I changed the cued rule so stay is asked only where nothing lands, and the gates were hashed after that change. No scored seed had been run.
