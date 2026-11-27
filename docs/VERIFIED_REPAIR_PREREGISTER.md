# Verified repair campaign — pre-registered gates

Written **before** evaluation seeds 0–3. Debug seed 100 is excluded from every gate.
Gate hash `1c44169702f15fb3`. A result JSON with a different hash was not scored under this document.

Device: CPU. No GPU is present on this machine, and no external API model is used.

A claim is **SURVIVE** only if every numeric test below holds on the pooled seeds 0–3 **and** on the blind seeds 2–3 alone. A failed **protocol** gate **VOIDs** every claim in that experiment. A failed **hypothesis** gate **FALSIFIES** that claim. Thresholds are not moved after the eval seeds run.

## 1. Lattice ICL vs textbook NRLS

World: synthetic lattice walks. `d=32`, `64` cabinets, `8` slots, `8` walks. `μ` rows are unit Gaussians. Walk `w` owns cabinets `c ≡ w (mod 8)`. Linear law `y = normalize(W_w x)` with `W_w = 0.75 Q_w + 0.25 I` on the **noisy** `x` (`noise=0.02`). Train walks are even ids. Held walks are odd ids. Episodes have `K=16` demos. Validation uses 128 episodes from train walks. Test uses 256 episodes from held walks. Row pools are disjoint. Demos that share the query address are dropped.

Textbook arms, which are **not** IMM: ridge (`λ=0.01`) and normalized RLS (unit keys, Sherman–Morrison, `P0 = I/λ`, `β=1`). TF-family peer: 8 steps of in-context gradient descent on least squares. Step size is chosen on validation from [0.05, 0.2, 0.5, 1.0].

IMM arms, in tie-break order: output lattice snap of the ridge prediction, input lattice snap then ridge, a law bank of **train-walk** maps, and an address-transition arm (majority cabinet and slot delta from decoded demos, then emit the lattice point). The law bank is fit on the train-walk pool, not on the episode, and is keyed by the decoded cabinet. Held walk ids are absent from the bank. The address arm sees demo vectors only. No IMM arm receives the walk id.

Native control, same address arm, different law: `y` is the lattice point of slot `s+1` (circle radius 0.35). This only checks that the arm is not a strawman.

### Protocol
- **HI-P-HONEST.** Same-address demo count is 0.
- **HI-P-CREDIT.** The selected arm's family is IMM and its component is one of ['lattice_output_snap', 'lattice_input_snap', 'law_bank', 'address_transition']. Ridge or NRLS tagged as IMM fails this gate.
- **HI-P-SELECT.** The selected arm is the validation winner. Tie break is the order above. Test episodes are held walks only.
- **HI-P-CONTROL.** Address accuracy of `address_transition` on the native slot+1 world is ≥ 0.9.

### Hypotheses
- **HI-LATTICE-BEATS-NRLS.** Selected IMM acc@0.8 − max(NRLS, ridge) ≥ 0.02.
- **HI-TF-PEER.** Selected IMM acc@0.8 − GD-8 ≥ 0.02.
- **HI-TRAPS.** Noise demos and wrong-walk demos each score acc@0.8 ≤ 0.05 for ridge, NRLS, and the selected IMM arm.

Headline metric is acc@0.8 (cosine ≥ 0.8). Address accuracy is reported and is the control metric. NRLS or ridge winning is textbook, not IMM.

## 2. CES without a law id

Block lattice. `μ` is `24` orthogonal cabinets in `d_μ=24` (`12` fit, `4` val, `8` held). Slot circle radius 0.35 in `d_σ=8`, `12` slots. Noise 0.01. Laws, equal weight: ['plus1', 'plus3', 'mirror', 'hypernym']. Hypernym is a cycle **inside** the fit set, inside the val set, and inside the held set. It does not point from fit cabinets at held cabinets.

No arm that is scored as CES receives an integer law id or a law embedding. Context, when present, is `K=4` one-step pairs from **other slots of the same cabinet**. The query slot is not a demo.

Context candidate `context_es_structured`: from the demos, a μ delta and a 2×2 Procrustes map on the slot plane (reflections allowed), then a residual MLP (hidden 64) trained with energy score `β=1`, `M=4`, basin scale 0.05, plus a contraction penalty of weight 0.1 toward ρ≤0.4. 25 epochs, batch 64, `2048` fit samples, Adam lr 0.001, grad clip 5. Rollout is 4 free steps. Demos stay frozen. Address is read only at the end. Nothing snaps onto the lattice between steps.

Unconditioned candidate: the same residual MLP on `x` alone, trained on mixed laws.

Hard law+rebuild: the true address table and the true lattice. It is the baseline, not a CES arm.

Closed-form (correction set to 0) is a baseline, not a CES arm.

### Protocol
- **CE-P-HELD.** Fit, val, and held cabinet sets are pairwise disjoint.
- **CE-P-NOLAW.** Unconditioned `W1` has `32` input rows. Structured features have no law-id channel. A one-hot law id concatenated into the features fails this gate.
- **CE-P-HARD.** Hard law+rebuild t4 address ≥ 0.99.
- **CE-P-SANITY.** Noiseless closed form on fit cabinets, plus1, t1 address ≥ 0.99.

### Hypotheses
- **CE-UNCOND-HELD.** Unconditioned t4 ≥ 0.75, hard − uncond ≤ 0.15, and the minimum over the four laws ≥ 0.75. Also ρ < 0.7.
- **CE-CONTEXT-HELD.** The same three accuracy tests for the structured ES arm, ρ < 0.7, shuffle-demo t4 ≤ 0.25, and wrong-law-demo t4 ≤ 0.25.

A slot rotation is an isometry. ρ < 0.7 and a faithful rotation are in tension. Both gates are required. Passing only one is not a survive.

## 3. Gorilla, per-cabinet σ, no gold cabinet

`d_μ=24` orthogonal cabinets, `12` ducks and `8` gorillas, `16` slots, slot dimension 4, circle radius 0.35, noise 0.01.

**Frame world (the claim).** Each cabinet has its own proper rotation `Q_c`. Slot vectors are `Q_c` applied to a shared regular polygon. The successor is index +1 in that polygon. A shared linear map does not transfer.

**Phase world (diagnostic only).** The same circle, phase-shifted per cabinet. Not a claim.

**Gaussian cloud (trap).** Independent Gaussian slot vectors. Index +1 has no geometry.

The scorer is joint nearest neighbour of the full predicted vector against the catalog of every cabinet and slot. It does not insert the gold cabinet.

The frame arm may see an **unlabeled** census of every slot's `x` in the cabinet (no `y`). Zero-shot uses no gorilla `y`. One-bit uses one labeled pair on slot 0, and that slot is not scored. The sign of the step is the sign of that pair's angle in the cabinet PCA plane. Zero-shot fixes the sign at +1.

μ-swap replaces the predicted μ block with the **negative of the gold μ**, then re-scores with the joint neighbour. Gold-cabinet injection (score slot inside the gold cabinet) is a mutation, not an arm.

Anneal: per-duck codebook `σ_p`, initialized at 0, Adam lr 0.05 for 80 steps, loss `‖σ_p[c, s+1] − y_σ‖²`. Duck slot indices may be used. Gorilla labels may not. Transfer applies nearest-next in the duck codebooks to gorilla `σ`.

### Protocol
- **GO-P-SCORER.** Joint-scorer address after μ-swap ≤ 0.15 on the one-bit frame arm.
- **GO-P-NOSIGN.** The zero-shot and one-bit arms do not read the gold successor except the single labeled pair.
- **GO-P-CENSUS.** With the census replaced by the query alone, one-bit frame address ≤ 0.25.
- **GO-P-GAUSS.** One-bit address on the Gaussian cloud ≤ 0.25.
- **GO-P-GRAD.** Anneal gradient norm of `σ_p` at step 0 is > 0.
- **GO-P-SANITY.** One-bit address on **train** ducks in the frame world ≥ 0.95. If this fails the arm is broken.

### Hypotheses
- **GO-ZERO-SHOT.** Zero-shot frame arm, gorilla address ≥ 0.9.
- **GO-ONE-BIT.** One-bit frame arm, gorilla address ≥ 0.9, and the scorer protocol gates hold.
- **GO-ANNEAL.** max `|σ_final − σ_init|` ≥ 0.01 and duck address lift ≥ 0.05.
- **GO-ANNEAL-TRANSFER.** Duck codebooks, zero-shot on frame gorillas, address ≥ 0.9.

Full-x ridge trained on ducks is a textbook baseline. It is not an IMM arm. The phase world is not a claim.

## Verdict rule

Campaign status, separate from the claim table:

- **VERIFIED** — every hypothesis above is SURVIVE, and the verify script catches every re-injected defect.
- **PARTIAL** — the verify script catches every re-injected defect and reproduces the saved numbers, and at least one hypothesis is not SURVIVE.
- **NOT_VERIFIED** — reproduction fails, a re-injected defect is not caught, or a protocol gate VOIDs an experiment whose hypothesis was scored as SURVIVE.

## Re-injected defects the verify script must catch

| Defect | Real run | Mutated run |
|---|---|---|
| Same-address demos kept | HI-P-HONEST passes | fails |
| Ridge labelled IMM | HI-P-CREDIT passes | fails |
| Law-id one-hot on the CES features | CE-P-NOLAW passes | fails |
| Gold cabinet inserted in the gorilla address | GO-P-SCORER passes | μ-swap stays high, gate fails |
| `σ_p` detached from the anneal loss | GO-P-GRAD passes and Δσ clears | gradient 0 and Δσ fails |
