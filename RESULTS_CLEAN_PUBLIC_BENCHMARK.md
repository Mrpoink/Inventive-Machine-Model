# Clean public benchmark + adversarial verify

**Overall: `CLEAN_CONTINUITY`.** Adversarial verify: **`VERIFIED`**.  
`continuity_with_published=true`. **`public_beat_claim=false`**.

Protocol: **`fair_budget_walks`** (10k train / 20 ep; frequency `words_20k` preferred).  
Stack scored: lattice μ+σ GeometryTokenizer + EmbMiddle / Procrustes.  
Pooled μ-birth / constrained emit / law-bank cues are **not** claimed as public beats.

## Fair TF vs geom vs published

| Arm | Metric | Published | Now | Geom vs TF (now) | Status |
|-----|--------|----------:|----:|------------------:|:------:|
| all_sup | acc@0.8 | 0.9412 / 0.9183 | 0.9412 / 0.9183 | geom > tf | SIMILAR |
| all_sup | emb_cos | 0.8726 / 0.8601 | 0.8726 / 0.8601 | geom > tf | SIMILAR |
| half_sup | acc@0.8 | 0 / 0 | 0 / 0 | — | SIMILAR |
| half_sup | emb_cos | 0.0728 / 0.0687 | 0.0728 / 0.0687 | — | SIMILAR |
| half+ICL | acc@0.8 | 0.5547 / 0 | 0.5547 / 0 | geom ≫ tf | SIMILAR |
| half+ICL | emb_cos | 0.7897 / 0.0757 | 0.7922 / 0.0764 | geom ≫ tf | SIMILAR |

## Open-English walks (fair budget) vs published

| Metric | Published | Now (fair 10k/20ep) | TF now | Status |
|--------|----------:|--------------------:|-------:|:------:|
| all_held cos | 0.872582… | **0.872582…** | 0.0974 | SIMILAR |
| half_held cos | 0.064156… | 0.064156… | 0.0013 | SIMILAR |
| half+ICL held | 0.796558… | 0.794823… | — | SIMILAR |
| shuffle_dead | 0.076 | 0.076 | — | SIMILAR (≤0.25) |

## Budget-mismatch trap (12k/25ep) — do **not** claim as beat

| Metric | Published | Leak budget now | Δ | Status |
|--------|----------:|----------------:|--:|:------:|
| all_held cos | 0.872582… | **0.889773…** | **+0.0172** | **IMPROVED_LEAK** |

Old +0.017 walks leak **reappears** under the documented walks default and is **refused** as a beat.

## Adversarial verify — VERIFIED

| Trap | Pass |
|------|:----:|
| Recompute judgments match | ✓ |
| Fair geom/tf similar | ✓ |
| Fair-budget walks recovers published | ✓ |
| Fair-budget no IMPROVED_LEAK | ✓ |
| Leak budget flags IMPROVED_LEAK (~+0.017) | ✓ |
| `public_beat_claim=false` | ✓ |
| Old +0.017 not claimed as beat | ✓ |
| Shuffle / zero / wrong-map negatives | ✓ |

Soft fails: none. Hard fails: none.

## Reproduce

```bash
cp python/data/words_20k.txt /tmp/words_20k.txt   # if missing
# words_alpha at /tmp/words_alpha.txt
PYTHONPATH=python python3 python/experiment_clean_public_benchmark.py --n-seeds 2
PYTHONPATH=python python3 python/verify_clean_public_benchmark.py
```

## Time / space (same fair run)

See `RESULTS_TIME_SPACE_FAIR_BUDGET.md`. all_sup wall train: geom **~3.2 s** vs TF **~7.6 s** (~2.4×); params 98.9k / 97.9k; peak RSS ~416–421 MB (CPU).

## Artifacts

- `public/data/experiment_clean_public_benchmark.json`
- `public/data/clean_public_benchmark_numbers.json`
- `public/data/time_space_fair_budget_numbers.json`
- `public/data/experiment_clean_public_fair_tf.json`
- `public/data/experiment_clean_public_walks_fair_budget.json`
- `public/data/experiment_clean_public_walks_leak_budget.json`
- `public/data/verify_clean_public_benchmark.json`
- `python/data/words_20k.txt` (frequency list required for published occupancy)
