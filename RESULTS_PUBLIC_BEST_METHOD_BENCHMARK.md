# Public best-method benchmark (IMM-49)

**Overall: `PUBLIC_BEAT` (half_icl only).** Adversarial: **`VERIFIED`**.  
`continuity_with_published=true`. **`public_beat_claim=true`** (scoped).  
`is_general_model=false`. Mode bits banned.

Protocol: **`fair_budget_walks`** (10k/20ep; frequency `words_20k`).  
CURRENT BEST IMM public walk method = EmbMiddle + best protocol-safe ICL fold  
(Procrustes / ridge / Delta-LMS / seq-Delta-LMS). ComposeTF param-matched.

## Headline vs prior clean public

| | Prior clean public | This run |
|--|-------------------:|---------:|
| overall | `CLEAN_CONTINUITY` | **`PUBLIC_BEAT`** (ICL) |
| `public_beat_claim` | false | **true** (half_icl only) |
| all_sup geom/tf @0.8 | 0.941 / 0.918 | 0.941 / 0.918 (identical) |
| half_sup @0.8 | 0 / 0 | 0 / 0 |
| half_icl geom→best_imm @0.8 | Procrustes **0.555** | **ridge 0.727** (+0.172) |
| half_icl TF @0.8 | 0 | 0 |
| walks fair all_held | 0.872582… | 0.872582… |
| walks leak Δ | +0.017 IMPROVED_LEAK | +0.017 IMPROVED_LEAK (refused) |

## Fair suite — best IMM vs ComposeTF

| Arm | Prior geom | Best IMM | ComposeTF | Published geom / TF |
|-----|----------:|---------:|----------:|--------------------:|
| all_sup acc@0.8 | 0.941 | 0.941 (EmbMiddle) | 0.918 | 0.941 / 0.918 |
| all_sup emb_cos | 0.873 | 0.873 | 0.860 | 0.873 / 0.860 |
| half_sup acc@0.8 | 0 | 0 | 0 | 0 / 0 |
| half_icl acc@0.8 | 0.555 Procrustes | **0.727 ridge** | 0 | 0.555 / 0 |
| half_icl emb_cos | 0.790 | **0.876** | 0.073 | 0.790 / 0.076 |

ICL fold candidates (2-seed mean): ridge **0.727** · Delta-LMS 0.633 · seq-Delta-LMS 0.609 · Procrustes 0.555.  
Noise / wrong-walk traps on best_imm: **0 / 0**.

## Open-English walks

| Meter | Fair 10k/20ep | Leak 12k/25ep | Status |
|-------|--------------:|--------------:|:------:|
| all_held cos | **0.872582…** | 0.889773… (+0.017) | fair SIMILAR / leak IMPROVED_LEAK |
| half_held cos | 0.064 | 0.063 | SIMILAR |
| half+ICL held | 0.795 | 0.794 | SIMILAR |

## Fold composition (honest)

| Fold | Into public walks? | Note |
|------|:------------------:|------|
| EmbMiddle all/half_sup | yes | CES does **not** replace (would need gold-k crutch) |
| Procrustes / ridge / Delta-LMS ICL | yes | Delta-bind spirit → walk-map fit |
| Sequence-Delta coding nest/state | **no** | coding proxy only (nest≈0.97; TF bracket anchor 1.0) |
| e2e_middle_Lk / CES emit | **no** | controlled harness; not open-k walks |
| block-orth gorilla / Delta naming | **no** | gorilla=1.0 / held 1.0/0.0 honesty |

## `public_beat_claim` reading

**true**, scoped to **half_icl** under fair budget: best IMM closed-form fold (ridge; Delta-LMS also clears) beats published Procrustes geom **and** matched ComposeTF, with continuity on all_sup/walks, leak trap still flagged and refused as a walks beat, and ICL negatives dead.  
Not a general-model claim. half_sup remains 0. all_sup unchanged vs prior clean.

## Reproduce

```bash
cp -f python/data/words_20k.txt /tmp/words_20k.txt
# words_alpha at /tmp/words_alpha.txt
PYTHONPATH=python python3 python/experiment_public_best_method_benchmark.py --n-seeds 2
PYTHONPATH=python python3 python/verify_public_best_method_benchmark.py
```

## Artifacts

- `public/data/experiment_public_best_method_benchmark.json`
- `public/data/public_best_method_benchmark_numbers.json`
- `public/data/experiment_public_best_method_fair.json`
- `public/data/experiment_public_best_method_walks_fair_budget.json`
- `public/data/experiment_public_best_method_walks_leak_budget.json`
- `public/data/experiment_public_best_method_fold_probes.json`
- `public/data/verify_public_best_method_benchmark.json`
