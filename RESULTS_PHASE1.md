# Phase 1.1–1.3 — real GloVe slice

```bash
python3 experiment_phase1_real_emb.py --max-vocab 1000 --n-seeds 3 --max-epochs 40 --walk det_nn
```

Verdict: **`PHASE1_TASK_OK_NO_IDEA_WIN`**

- Task learnable (`nn_baseline=1.0`, best seen ~0.91)
- Ideas do **not** beat controls (`tied_ce`, `raw_dist`)

## Means (3 seeds)

| Arm | Seen acc | Hold acc | Seen MRR | Hold MRR |
|-----|----------|----------|----------|----------|
| **raw_dist** | **0.906** | **0.908** | **0.943** | **0.942** |
| tied_ce | 0.663 | 0.551 | 0.783 | 0.735 |
| flat_untied | 0.805 | **0.000** | 0.846 | 0.002 |
| idea_soft | 0.474 | 0.090 | 0.629 | 0.407 |
| lattice | 0.125 | 0.042 | 0.267 | 0.177 |

Codebook: C=64,S=8, coverage ~0.38–0.40 (crowded; many words/address).

## Reading
1. Deterministic 1-NN walk fixed the probe (earlier ~4% was Bayes-capped stoch walks).
2. **Winner = `raw_dist`** (no codebook): distance-softmax on raw GloVe already invents holdouts.
3. **Idea encode hurts** vs raw emb on this slice — lattice quantization loses signal.
4. Untied CE still cannot invent (holdout 0) — head-contract plague remains.
5. Tied CE invents moderately without Ideas.

**Implication for theory:** geometric spelling works on real emb; **μ+σ Idea codebook is not buying anything here** vs using E directly. Next: richer/real text (Phase 2), or rethink when a codebook helps (sparser roles, less crowding, fit on contexts not types).
