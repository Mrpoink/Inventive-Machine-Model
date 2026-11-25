# Time/space under fair_budget_walks

Fresh fair-budget rerun with wall time / params / peak RSS for Geom vs matched ComposeTF.

**Quality:** `CLEAN_CONTINUITY` · Adversarial **`VERIFIED`** · `public_beat_claim=false`  
**Cost:** `TIME_SPACE_PROFILED` (CPU; GPU mem unavailable)

Protocol: 10k train / 20 ep / `words_20k` / 2 seeds. Same hardware/run for geom and TF.

## Quality + time/space (all_sup)

| | Geom (EmbMiddle) | ComposeTF | Notes |
|--|-----------------:|----------:|-------|
| acc@0.8 | **0.9412** | 0.9183 | quality continuity |
| emb_cos | **0.8726** | 0.8601 | |
| params | 98,880 | 97,920 | ratio ≈ 0.990 |
| train (s) | **3.16** | 7.63 | **~2.44×** geom faster |
| eval (s) | 0.014 | 0.010 | |
| total (s) | **3.18** | 7.64 | |
| peak RSS (MB) | 416 | 421 | process-cumulative; prefer params/time |
| GPU peak mem | — | — | CPU runner |

## Continuity / leak

| Check | Result |
|-------|--------|
| walks fair all_held | 0.872582… ≡ published |
| leak 12k/25ep all_held | 0.889773… (+0.017 IMPROVED_LEAK trap) |
| beat claim | **false** |

## Encode complexity

Geom compose: **O(C+S)** factorized. ComposeTF attention: **O(T² · d)** (supervised T=1).

## Reproduce

```bash
cp python/data/words_20k.txt /tmp/words_20k.txt
# words_alpha at /tmp/words_alpha.txt
PYTHONPATH=python python3 python/experiment_clean_public_benchmark.py --n-seeds 2
PYTHONPATH=python python3 python/verify_clean_public_benchmark.py
```

## Artifacts

- `public/data/time_space_fair_budget_numbers.json`
- `public/data/experiment_clean_public_benchmark.json`
- `public/data/experiment_clean_public_fair_tf.json` (includes `time_space`)
- `public/data/verify_clean_public_benchmark.json`
