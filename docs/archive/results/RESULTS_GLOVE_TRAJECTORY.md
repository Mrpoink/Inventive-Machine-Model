# GloVe sentence trajectory map

**Corrected verdict: `TRAJECTORY_MOSTLY_MUSH`**  
(Auto-label said STRUCTURE because PREP→DET cos is high; that is closed-class glue, not idea motion.)

## Fox path: “the fox jumped over the hare”

| step | pair | step cos | ‖Δ‖ |
|------|------|----------|-----|
| 1 | the→fox | 0.48 | 1.02 |
| 2 | fox→jumped | 0.30 | 1.19 |
| 3 | jumped→over | 0.60 | 0.89 |
| 4 | over→the | **0.82** | 0.59 |
| 5 | the→hare | 0.15 | 1.30 |

Turns ~90–123° — hard zig-zag, not a smooth curve. PCA-2D paths: `public/data/glove_trajectory_paths.svg` (only ~30% variance in 2D → projection looks noisy by construction).

## Cross-sentence tests (20 grammatical sentences)

| Probe | Result |
|-------|--------|
| Mean successive cos vs **token-shuffle null** | **0.563 vs 0.570** (z ≈ −0.5) → **order does nothing** |
| Mean turn° vs shuffle | 117° vs 123° (z ≈ −3) → slightly less wild, still ~right-angle zig-zag |
| Velocity autocorr | **−0.21** → anti-persistent (stock-like mean reversion) |
| PREP→DET step cos | **0.83** → closed-class co-occurrence island |
| CONTENT→CONTENT vs content-shuffle | 0.53 vs 0.49 (z ≈ 2.1) → **weak** local similarity only |
| Successive unit cos vs random pairs | 0.56 vs 0.53 → almost no directional corridor |

## Reading

- Clustering by **position** or **direction** on GloVe both fight co-occurrence soup: neighbors share stats, not a teachable trajectory law.
- Deterministic “idea motion” is **not** sitting in raw GloVe paths. GloVe is fine for similarity / next-token-ish proximity; bad as a dynamical system for ideas.
- Next step: **build embeddings whose motion we define**, then hang an idea lattice on that — don’t keep hunting motion in GloVe.
