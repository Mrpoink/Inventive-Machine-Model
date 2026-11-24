# Time / space comparison (public bridge)

Profiled by `python/benchmark_time_space.py` (2 seeds, max_train=6000, epochs=6, CPU).

## Verification status (related runs)

| Run | Verdict |
|-----|---------|
| Public few-shot SST-2 / AG News | **`PUBLIC_FEWSHOT_VERIFIED`** |
| Fair walk TF harness | **`FAIR_TF_BENCHMARK_VERIFIED`** |
| This time/space profile | **`TIME_SPACE_PROFILED`** (measurement, not accuracy gates) |

Yes — the accuracy benchmarks were adversarially / protocol-verified. This profile only measures cost.

## Space

| Piece | Size |
|-------|------|
| Lattice \(\mu+\sigma\) | ~68 KB |
| Catalog (optional) | ~1.0 MB |
| Lexicon est. (20k) | ~0.3 MB |
| **Lattice total est.** | **~1.3 MB** |
| GeomPoolClf params | ~99.0k |
| ComposeTFClf params | ~90.8k |

Process peak RSS on this runner was ~0.7–0.8 GB (Python + datasets + tensors); not model weights alone. Prefer param / lattice figures for apples-to-apples space.

## Time (wall-clock, mean of 2 seeds)

### SST-2

| | Geom | TF | Geom faster |
|--|------|-----|-------------|
| Train | **1.4 s** | 17.9 s | **~15×** |
| Eval | 0.005 s | 0.034 s | ~7× |
| Encode (shared) | 0.16 s | 0.16 s | — |
| Acc (same setting) | 57.5% | 57.0% | ≈ tied |

### AG News

| | Geom | TF | Geom faster |
|--|------|-----|-------------|
| Train | **0.8 s** | 16.8 s | **~21×** |
| Eval | 0.04 s | 0.35 s | ~9× |
| Encode (shared) | 0.72 s | 0.72 s | — |
| Acc (same setting) | 48.7% | 48.6% | ≈ tied |

## Reading
Under matched ~100k params and similar accuracy, the **pool+MLP geom head trains an order of magnitude faster** than the sequence ComposeTF on CPU. Lattice storage stays ~MB. Peak RSS is dominated by the process/dataset, not the classifier weights.

**Harsh re-check:** that speed gap is architecture (pool MLP vs attention), not a free lunch — see `VERIFY_HARSH_FAIRNESS.md` (`KILLED_SPEED_MYSTERY`). Pool-vs-pool ≈ same time/acc.

Artifact: `public/data/benchmark_time_space.json`
