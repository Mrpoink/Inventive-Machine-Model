# Public/fair: law-bank + n+1 birth suite

**Verdict: `PARTIAL`**

- **`continuity_with_published`: true** (20k / 256 / 16 / 64, `/tmp/words_alpha.txt`, 2 seeds)
- **`public_beat_claim`: false** (walks leak flag; invent is not a walks race)

## Fair TF vs published

| Metric | Published | Now | Status |
|--------|----------:|----:|:------:|
| all_sup geom acc@0.8 | 0.9412 | 0.9412 | SIMILAR |
| all_sup TF acc@0.8 | 0.9183 | 0.9183 | SIMILAR |
| half_sup geom | 0.0 | 0.0 | SIMILAR |
| half_icl geom | 0.5547 | 0.5547 | SIMILAR |
| half_icl TF | 0.0 | 0.0 | SIMILAR |

## Open-English walks vs published

| Metric | Published | Now | Δ | Status |
|--------|----------:|----:|--:|:------:|
| all held cos | 0.8726 | **0.8898** | **+0.017** | **LEAK** (confirmed) |
| half held cos | 0.0642 | 0.0628 | −0.001 | SIMILAR |
| half+ICL held | 0.7966 | 0.7957 | −0.001 | SIMILAR |

## Law-bank + n+1 birth (same published vocab budget)

**Birth verdict: `VERIFIED`** (fresh seed also passes). Spawned cab used=1.0; churn=0; free=0; legal birth≈0.008.

## Reading
Fair TF bit-matches published. Walks `all_held_cos` rose ~0.017 under continuity → **LEAK** (published headline bit-matched fair geom emb_cos; fair budget recovers it — see `RESULTS_ADVERSARIAL_WALKS_LEAK.md`). Birth invent gates pass on the public tokenizer budget. Overall **PARTIAL**; no beat claim.

## Artifacts
- `public/data/experiment_public_law_bank_nplus1.json`
- `public/data/verify_public_law_bank_nplus1.json`
- `public/data/experiment_public_fair_tf_rerun.json`
- `public/data/experiment_public_open_walks_rerun.json`
- `public/data/experiment_public_law_bank_nplus1_birth.json`

## Reproduce
```bash
PYTHONPATH=python python3 python/experiment_public_law_bank_nplus1.py --n-seeds 2
PYTHONPATH=python python3 python/verify_public_law_bank_nplus1.py
```
