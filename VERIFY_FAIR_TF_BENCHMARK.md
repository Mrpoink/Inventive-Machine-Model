# Verify fair TF benchmark

Fresh re-run via `python/verify_fair_tf_benchmark.py` (2 seeds).

## Overall: `FAIR_TF_BENCHMARK_VERIFIED`

| Check | Pass |
|-------|------|
| Params matched (±5%) | yes (0.990) |
| Assignment RT | yes |
| Oracle ~perfect @0.8 | yes |
| Chance floor | yes |
| all ≫ half (geom) | yes |
| ICL ≫ half (geom) | yes |
| ICL noise / wrong hurt | yes |
| best_case present each arm | yes |
| Same n held / same ICL episodes | yes |

Protocol is comparable and re-runnable; results not inflated by vocab-embed size or mismatched splits.
