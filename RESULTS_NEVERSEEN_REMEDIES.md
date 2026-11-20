# Never-seen remedies (audit-fixed rerun)

Local rerun after audit fixes (`LOCAL_RERUN_AUDIT_FIXES.md`).  
Overall: **`REMEDIES_PASS`** — **lattice PASS**; baseline / factorized / combo **FAIL** invent.

Protocol: auto_peel codebook; ~25% `(c,s)` holdout from LM targets; **world-space** rotate bar; 48 epochs; pass = holdout≈seen and holdout≈world-rotate (≈ Bayes on this generator).

## Method verdicts

| Method | Verdict | Meaning |
|--------|---------|---------|
| **lattice (1)** | **PASS** | Holdout matches seen and world-rotate on key cells |
| baseline | FAIL | Seen OK (~0.78–0.85); holdout ~0.02–0.07 |
| factorized (2) | FAIL | Same invent failure |
| combo (1+2) | FAIL | Same invent failure |

## Means (world-space) — lattice vs baseline

| Cell | lattice hold / seen / h/s / Δrot | baseline hold / seen |
|------|----------------------------------|----------------------|
| M/additive | **0.865 / 0.861 / 1.00 / 0.000** | 0.074 / 0.828 |
| M/slot_dominates | **0.865 / 0.861 / 1.00 / 0.000** | 0.074 / 0.828 |
| M/additive_hi_sep | 0.794 / 0.841 / 0.95 / −0.071 | 0.074 / 0.828 |
| S/slot_dominates | **0.873 / 0.872 / 1.00 / 0.000** | 0.023 / 0.848 |
| S/additive | 0.755 / 0.808 / 0.91 / −0.118 | 0.029 / 0.783 |
| S/additive_hi_sep | 0.613 / 0.830 / 0.74 / −0.260 | 0.023 / 0.848 |

World rotate on holdout is stable **~0.865–0.873** (Bayes).

## Reading
1. **Continuous lattice decode composes never-seen addresses** when trained long enough with a correct codebook — holdout tracks the Bayes/rotate rule, not CE memorization.
2. That is **not** beating the hand rule; it is matching it via `ê → full lattice NN`.
3. Discrete CE / factorized / combo still cannot invent holdout `(c,p)` under honest masking.
4. Pre-fix S≫M “lattice only works on S” was under-training + wrong rotate index space — **M lattice now matches Bayes** on additive and slot_dominates.
