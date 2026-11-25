# English law-bank + discrete n+1 cabinet birth

**Verdict: `VERIFIED`** (fresh-seed verify also `VERIFIED`)

**`continuity_with_published`: false** → **`public_beat_claim`: false**

## Claim
Abstain→spawn (μ_new = Gram–Schmidt residual; thr = 0.99-quantile of train cabinet distances) integrates with law chooser + rebuild on open-English additive lattice. Spawned \(c_{\mathrm{new}}\) is actually used.

## Pre-registered gates (mean, 2 seeds)

| Gate | Value | Pass |
|------|------:|:----:|
| legal birth rate | 0.008 | ✓ |
| far birth rate | 1.000 | ✓ |
| far second-pass (churn) | 0.000 | ✓ |
| **spawned cab used** (encode==c_new) | **1.000** | ✓ |
| spawned plus1 addr / cab | 1.000 / 1.000 | ✓ |
| register-after-birth word | 1.000 | ✓ |
| free spawned plus1 | 0.000 | ✓ (not a win) |
| birth beats free | 1.000 | ✓ |
| μ/σ frozen on tokenizer | true | ✓ |

## Reproduce
```bash
PYTHONPATH=python python3 python/experiment_english_law_bank_nplus1_birth.py --n-seeds 2
PYTHONPATH=python python3 python/verify_english_law_bank_nplus1_birth.py
```

Artifacts:
- `public/data/experiment_english_law_bank_nplus1_birth.json`
- `public/data/verify_english_law_bank_nplus1_birth.json`
