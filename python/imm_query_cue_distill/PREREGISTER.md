# Query-cue distill — pre-registration

Written before any seed 0, 1, 2, 3 or fresh seed 7 run. Debug seed 100 is excluded and may be used only to make the code run.

gate_hash (sha256 of the canonical gate blob below): `4568cb4e9bea3995af4b6e00c8c10446b5016e8e3a41c9cc90ead8f1fb82d532`

Package: `python/imm_query_cue_distill/` (new, branch off `main` at `10dbaea`). Model that wrote it: claude-sonnet-5-5-high.

## What this is, in plain words

The open hole is "which law k did this step use, when all I get at test time is the query x?"  This experiment asks one narrow thing: if we let a *teacher* look at the training pairs (x, after) and compute how well each law's rebuild explains the after, then squash those soft scores into a head that only ever sees x, does that head beat chance on held-out queries once the after is gone?

## Hard bans (strict)

No earlier scaffold, experiment module, residual/energy bakeoff code, CE sidecar, `law_scorer` as the chooser, mode bits, or ICL demos at test. Everything lives in the new package, written fresh. The rebuild residual is re-implemented from scratch inside the package and is used **only on train pairs** to make soft targets. At inference the chooser takes x and nothing else.

## Fresh world (re-implemented, not imported)

- 16 slots on a circle, slot embedding σ_s = 4 frequencies of (cos, sin), so d_slot = 8, unit-norm.
- 32 cabinets (24 train, 8 held-out), μ_c random unit vectors in d_mu = 56. A fixed parent map gives each cabinet a different parent cabinet (never itself).
- x = [μ_c ; σ_s] (64-d). Five laws on that lattice: `plus1` (s→s+1), `plus3` (s→s+3), `mirror` (s→−s mod 16), `identity`, `hypernym` (μ_c→μ_parent(c), σ fixed).
- Pair: y = law_k(x) + Gaussian noise (std 0.03 per dim).
- k is drawn **uniform and independent of the address (c, s)**. That is the same convention the earlier query-k work used, and it matters: it means the best any query-only reader can do is chance, 0.20. The experiment is a real test of whether distillation can sneak out more than the world holds, not a hope that it will.
- Train: 24 cabinets × 16 slots × 6 reps. Held-out test: 8 unseen cabinets × 16 slots × 8 reps = 1024 queries per seed.
- mirror and identity coincide at slots 0 and 8; the teacher can't tell them apart there. That is a property of the lattice, not a bug, and gold k is still the label we score against.

## Arm under test

**distill_head**: teacher soft target q_j = softmax_j(−‖y − law_j(x)‖² / 0.5) computed on **train pairs only**; head = MLP(64→128→128→5), input x only, loss = KL(q ‖ head(x)), Adam lr 2e-3, wd 0.01, batch 256, 30 epochs. At test: argmax head(x). The after never enters.

## Controls (not eligible to win)

- `hard_ce_head` — same MLP, hard gold labels, cross-entropy. Is the soft target buying anything?
- `shuffled_target_head` — soft targets permuted across train pairs. Must sit at chance.
- `constant_prior` — always the most common train law. Must sit at chance.
- `teacher_oracle` — argmax of the rebuild residual **on the test pair with its after**. Not query-only; this is only the ceiling for how readable k is *if* the after were there.
- `coupled_world` positive control — separate world where k = a fixed function of the slot. The same distill pipeline must clear 0.80 held-out there. If it can't, the harness is broken and the whole run is VOID.
- `y_invariance` — at test, replace every y with random noise: head logits must be identical (|diff| ≤ 1e-6). Proves the chooser is query-only by construction, not by hope.

## Gate (the only thing that counts)

Held-out-cabinet query-only accuracy for `distill_head` is **above chance** (chance = 0.20). PASS needs all of:

1. pooled over seeds 0, 1, 2, 3, 7 (N = 5120): accuracy ≥ 0.23 (margin ≥ 0.03), and
2. one-sided exact binomial p < 0.001 against chance 0.20, and
3. at least 4 of the 5 seeds individually above 0.20.

Secondary, reported but not gating: accuracy on seen-address fresh reps (train cabinets, new k draws), held-out KL of the head to the teacher vs a uniform predictor, mean teacher entropy, the plug-in MI between k and address (a leak check on the sampler).

## VOID (not PASS, not FAIL) if

- `y_invariance` is violated,
- `coupled_world` distill < 0.80,
- `teacher_oracle` < 0.85,
- the shuffled-target control also clears the pooled gate (then the gate is measuring something other than the soft labels).

## Expected outcome (written down before running, so it can be wrong)

I expect FAIL at ~0.20. With k independent of the address, the soft labels carry no information about x that a query-only head could use; distillation can only fit the marginal. A PASS would mean either a sampler leak (check MI), or the lattice carrying k in x after all. I'll report whichever happens, soft or not.

## Gate blob

```json
{"controls":{"constant_prior_pooled_max":0.23,"coupled_world_distill_min":0.8,"shuffled_target_pooled_max":0.23,"teacher_oracle_min":0.85,"y_invariance_max_abs_logit_diff":1e-06},"debug_seed_excluded":100,"fresh_seed":7,"gate":{"chance":0.2,"pooled_binom_p_max":0.001,"pooled_margin_min":0.03,"primary":"held-out cabinets, argmax head(x) == gold k","seeds_above_chance_min":4,"seeds_total":5},"head":{"batch":256,"epochs":30,"hidden":128,"input":"x_only","loss":"KL(teacher_soft || head)","lr":0.002,"weight_decay":0.01},"seeds":[0,1,2,3],"teacher":{"residual":"squared_l2(y, law_j(x)) over the 5 lattice rebuilds","temperature":0.5,"train_pairs_only":true},"void_if":["y_invariance violated","coupled_world_distill<0.8","teacher_oracle<0.85","shuffled-target arm also clears pooled gate"],"world":{"d_mu":56,"d_slot":8,"k_sampling":"uniform_independent_of_address","laws":["plus1","plus3","mirror","identity","hypernym"],"n_held_cab":8,"n_laws":5,"n_slots":16,"n_train_cab":24,"test_reps":8,"train_reps":6,"y_noise_std":0.03}}
```
