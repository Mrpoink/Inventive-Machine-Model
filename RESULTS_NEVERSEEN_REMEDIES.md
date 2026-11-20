# Never-seen remedies (1 / 2 / 1+2)

```bash
cd python && python3 experiment_neverseen_remedies.py --scales S M --n-seeds 5
```

Artifact: `public/data/experiment_neverseen_remedies.json`  
Overall: **`REMEDIES_MIXED`**

Honest protocol: hold out ~25% of `(c,s)` from LM **targets**; codebook geometry known; compare vs chance and rotate rule.

| Method | Idea | Verdict |
|--------|------|---------|
| `baseline` | discrete CE on `(c,p)` | **FAIL** (hold ~0.01–0.06) |
| `lattice` **(1)** | predict continuous `ê` → full-lattice NN | **MIXED** — beats chance on some cells; does **not** clear rotate CI bar overall |
| `factorized` **(2)** | c-copy + Idea-agnostic p-head → compose | **FAIL** (small lift, bars not cleared) |
| `combo` **(1+2)** | soft `αμ+βσ` + MSE + lattice decode | **FAIL** (tracks factorized; misses lattice’s one win) |

## Headline means (holdout / seen / Δrotate)

| Cell | baseline | lattice (1) | factorized (2) | combo (1+2) |
|------|----------|-------------|----------------|-------------|
| S / slot_dominates | 0.01 / 0.87 / −0.31 | **0.67 / 0.85 / +0.35** | 0.03 / 0.86 / −0.29 | 0.03 / 0.86 / −0.29 |
| S / additive | 0.01 / 0.85 / −0.02 | 0.02 / 0.65 / −0.01 | 0.12 / 0.82 / +0.10 | 0.13 / 0.82 / +0.10 |
| M / additive | 0.05 / 0.86 / −0.07 | 0.20 / **0.48** / +0.07 | 0.10 / 0.84 / −0.03 | 0.11 / 0.85 / −0.02 |
| M / slot_dominates | 0.06 / 0.86 / −0.07 | 0.12 / **0.49** / −0.01 | 0.08 / 0.85 / −0.05 | 0.09 / 0.85 / −0.04 |

## Reading
1. **(1) Lattice** is the only method that sometimes invents holdout addresses: on **S / slot_dominates** holdout ~0.67 and mean Δrotate positive. Cost: on **M** scales, seen accuracy collapses (~0.4–0.5) — continuous `ê` is under-constrained for a bigger catalog.
2. **(2) Factorized** helps a little vs baseline on clean S worlds (~0.12 hold) but stays near chance on hard S/slot_dominates and never clears the rotate CI bar. Copy + shared p is not enough by itself under this masking.
3. **(1+2) Combo** behaves like factorized, not like lattice’s win — soft compose + CE anchors it back to discrete factor habits; it does **not** inherit the continuous lattice breakthrough.

**Bottom line:** continuous full-lattice decode can crack never-seen in a favorable regime; factorizing `(c,p)` alone does not; naively gluing them does not automatically get the best of both.
