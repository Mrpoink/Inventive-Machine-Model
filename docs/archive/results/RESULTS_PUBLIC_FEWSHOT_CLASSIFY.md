# Public few-shot classification (compose → classifier bridge)

Overall: **`PUBLIC_FEWSHOT_OK`** → verify **`PUBLIC_FEWSHOT_VERIFIED`** (yes, protocol re-verified).

Time/space vs matched TF: **`RESULTS_TIME_SPACE.md`** (geom ~15–21× faster train, ≈same acc).

Frozen GeometryTokenizer compose (ideas) → pool → class logits.  
Matched ~99k GeomPoolClf vs ComposeTFClf (no vocab embed). Headline = **accuracy %**.

| Benchmark | Source | Eval split |
|-----------|--------|------------|
| **SST-2** | `stanfordnlp/sst2` | validation (872) |
| **AG News** | `fancyzhx/ag_news` | test (7600) |

Train budget: up to 6000 examples (CPU); K∈{16,32} per class; 2 seeds.

## Results (mean accuracy)

### SST-2 (chance ≈ 50.9%)

| Arm | Geom | Matched TF | Arm best | Oracle (full best) |
|-----|------|------------|----------|--------------------|
| full | 57.4% | 56.7% | **58.0%** | **58.0%** |
| K=16 | 51.7% | 49.3% | 51.7% | 58.0% |
| K=32 | 52.5% | 49.5% | 52.5% | 58.0% |
| chance | — | — | 50.9% | — |

### AG News (chance = 25%)

| Arm | Geom | Matched TF | Arm best | Oracle (full best) |
|-----|------|------------|----------|--------------------|
| full | 48.7% | **49.2%** | **49.2%** | **49.2%** |
| K=16 | 32.1% | 29.5% | 32.1% | 49.2% |
| K=32 | 35.3% | 32.4% | 35.3% | 49.2% |
| chance | — | — | 25.0% | — |

Param ratio TF/geom ≈ 0.92 (within match band).

## Reading
- Bridge works: public accuracy is measurable and comparable.
- Absolute numbers are **modest** (lattice ≠ pretrained semantics) — expected.
- Full train clearly beats chance on AG News (+24pp); SST-2 edge over chance is small (~7pp).
- Geom ≈ TF under full train; few-shot is weak for both.
- Do **not** claim SOTA; claim: named-benchmark protocol with fair matched baseline.

Reproduce:
```bash
pip install -r python/requirements.txt
python python/experiment_public_fewshot_classify.py --n-seeds 2
python python/verify_public_fewshot_classify.py --n-seeds 2
```

Artifacts: `public/data/experiment_public_fewshot_classify.json`
