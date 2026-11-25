# IMM-3: Public / fair suite recheck

**Verdict: `PARTIAL`**  
**`continuity_with_published`: true** (same n_seeds=2, `/tmp/words_alpha.txt`, published budgets)

Re-ran the prior fair TF + open-English walks suite. Expect equal or worse vs last published numbers; flag any improvement for leakage. Do **not** claim beat.

## Fair TF (`RESULTS_FAIR_TF_BENCHMARK.md` budget)

| Metric | Published | Now | Δ | Status |
|--------|----------:|----:|--:|:------:|
| all_sup geom acc@0.8 | 0.9412 | 0.9412 | 0 | SIMILAR |
| all_sup TF acc@0.8 | 0.9183 | 0.9183 | 0 | SIMILAR |
| half_sup geom | 0.0 | 0.0 | 0 | SIMILAR |
| half_icl geom | 0.5547 | 0.5547 | 0 | SIMILAR |
| half_icl TF | 0.0 | 0.0 | 0 | SIMILAR |

## Open-English walks (`RESULTS_OPEN_ENGLISH_WALKS.md` budget)

| Metric | Published | Now | Δ | Status |
|--------|----------:|----:|--:|:------:|
| all held cos | 0.8726 | **0.8898** | **+0.017** | **IMPROVED_LEAK?** |
| half held cos | 0.0642 | 0.0628 | −0.001 | SIMILAR |
| half+ICL held cos | 0.7966 | 0.7957 | −0.001 | SIMILAR |

## Reading
- Fair TF bit-matched published means under the same seeds/budget — continuity holds; no claim of improvement.
- Walks **all_held_cos** rose by ~0.017 under the same declared budget. Flagged for leakage / nondeterminism; **not** treated as a win. Half and ICL held stay flat/slightly worse.
- Overall **`PARTIAL`**: suite mostly reproduces, but one headline moved up.

## Evidence paths
- `public/data/experiment_imm3_public_recheck.json`
- `public/data/verify_imm3_public_recheck.json`
- `public/data/experiment_imm3_fair_tf_rerun.json`
- `public/data/experiment_imm3_open_walks_rerun.json`
- baselines: `public/data/experiment_fair_tf_benchmark.published.json`, `public/data/experiment_open_english_walks_compare.published.json`

## Reproduce
```bash
PYTHONPATH=python python3 python/experiment_imm3_public_recheck.py --n-seeds 2
PYTHONPATH=python python3 python/verify_imm3_public_recheck.py
```
