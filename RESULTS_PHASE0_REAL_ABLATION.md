# Phase 0→1 real-data ablation — DONE

Protocol: [`PHASE0_REAL_ABLATION.md`](PHASE0_REAL_ABLATION.md)

```bash
python3 experiment_phase0_real_ablation.py \
  --max-vocab 2000 --n-seeds 2 --max-epochs 25 \
  --max-windows 4000 --fixed-cs 512,8
```

## Verdict

**`first_fail = S0_transition_geometry`** (both seeds)

Natural-language next-token is **not** embedding 1-NN. Phase-1 geometric invent still works on `det_nn` with the **same** GloVe table. The break is the **data assumption**, not “codebook forgot how to encode.”

## Stage ladder (means, 2 seeds)

| Stage | Metric | Result | Pass? |
|-------|--------|--------|-------|
| **S0** Wiki transition | nn1 / top5 / median rank | **0.008 / 0.062 / 194** | **FAIL** |
| S1 codebook | cov / recon÷random | 0.77 / 0.13 | OK |
| S2 round-trip | self-recover | 0.42 | OK |
| S3 idea signal | tok bigram / addr bigram | 0.184 / 0.176 | weak / mixed |
| S4 holdout addrs | overlap with seen addrs | ~0.32–0.44 | report |
| **S5** WikiText heads | best holdout | **~0.001** | invent FAIL |
| **S6** det_nn heads (same E) | raw hold / lattice hold | **0.93 / ~0.67** | invent OK |

### S5 WikiText (seen / hold)

| Arm | Seen | Hold |
|-----|------|------|
| flat_untied | ~0.19 | 0.000 |
| tied_ce | ~0.10 | 0.000 |
| raw_dist | ~0.13 | ~0.000 |
| lattice_A | ~0.09 | ~0.000 |

### S6 det_nn control (seen / hold)

| Arm | Seen | Hold |
|-----|------|------|
| flat_untied | ~0.99 | 0.000 |
| tied_ce | ~0.79 | **~0.74** |
| raw_dist | ~0.93 | **~0.93** |
| lattice_A | ~0.66 | **~0.67** (addr_h~0.89) |

## Insight for “how to fix”

1. **Don’t chase invent on WikiText with emb-distance heads** until the task has geometric structure (or you inject memory that *creates* a writable target).
2. Codebook/encode are not the first corpse — **S0** is.
3. Aligns with original product scope: **memory inject at a bottleneck**, not “GloVe NN = language.”

Artifact: `public/data/experiment_phase0_real_ablation.json`
