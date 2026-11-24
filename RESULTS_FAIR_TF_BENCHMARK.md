# Fair matched-capacity TF benchmark

Overall: **`FAIR_TF_BENCHMARK_OK`** → verify **`FAIR_TF_BENCHMARK_VERIFIED`**

Open-English walk world (same tokenizer, walks, splits). Headline metric: **acc@cos≥0.8 (%)**.

## Fairness
| Rule | Value |
|------|-------|
| EmbMiddle params | 98,880 |
| ComposeTF params (no vocab embed) | 97,920 |
| Ratio | 0.990 |
| Same world / seeds / held indices | yes |
| ICL episodes identical for geom vs TF | yes |

ComposeTF reads **compose vectors**, not token ids — removes the vocab-matrix size cheat from earlier TinyTransformer.

## Held-walk results (mean, 2 seeds)

| Arm | Geom | Matched TF | **Best case (arm)** | **Best case (oracle W)** |
|-----|------|------------|---------------------|---------------------------|
| **all_sup** | **94.1%** @0.8 (cos 0.87) | 91.8% @0.8 (cos 0.86) | geom 94.1% | **100%** |
| **half_sup** | 0.0% @0.8 (cos 0.07) | 0.0% @0.8 (cos 0.07) | ~0% | **100%** |
| **half_icl** (K=32) | **55.5%** @0.8 (cos 0.79) | 0.0% @0.8 (cos 0.08) | geom Procrustes 55.5% | **100%** |
| Chance | — | — | — | 0% @0.8 |

Secondary strict NN `addr_acc` (harsh on continuous \(Wx\)): all geom ~25%, ICL geom ~23%, oracle 100%.

## ICL traps (geom Procrustes)
Noise demos → 0% @0.8; wrong-walk demos → 0% @0.8.

## Reading
- Under **full supervision**, matched TF ≈ EmbMiddle (~92–94%). Fair race; neither inflated.
- **Half without demos** fails for both — comparable floor.
- **Held ICL**: closed-form Procrustes helps (~55% @0.8); this light meta-TF does **not** yet transfer (0%). Expected; not a claim that attention can’t, only that this matched setup doesn’t.
- Oracle shows the task ceiling is real (100%).

Reproduce:
```bash
python python/experiment_fair_tf_benchmark.py --n-seeds 2
python python/verify_fair_tf_benchmark.py --n-seeds 2
```

Artifacts: `public/data/experiment_fair_tf_benchmark.json`, `public/data/verify_fair_tf_benchmark.json`
