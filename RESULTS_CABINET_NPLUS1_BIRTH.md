# Cabinet invent as discrete n+1 birth

**Verdict: `VERIFIED`** (fresh-seed verify also `VERIFIED`)

Rule: if min distance to existing μ exceeds abstain threshold → allocate \(c_{\mathrm{new}}=n+1\), set \(\mu_{\mathrm{new}}\) from residual (orthogonalize/normalize vs bank), reuse σ ring, rebuild \(x'=[\mu_{\mathrm{new}};\sigma_s]\). Known cabinets stay nearest-μ. Slot chooser unchanged. Naming out of scope except optional register-after-birth.

## Pre-registered gates (mean, 2 seeds)

| Gate | Value | Pass |
|------|------:|:----:|
| legal birth rate | 0.010 | ✓ (≤0.05) |
| null birth rate | 1.000 | ✓ |
| null second-pass birth (churn) | 0.000 | ✓ |
| known nearest kept | 0.990 | ✓ |
| spawned plus1 addr / cab | 1.000 / 1.000 | ✓ |
| free spawned plus1 | 0.000 | ✓ (not a win) |
| birth beats free | 1.000 | ✓ |

## Reproduce
```bash
PYTHONPATH=python python3 python/experiment_cabinet_nplus1_birth.py --n-seeds 2 --epochs 20
PYTHONPATH=python python3 python/verify_cabinet_nplus1_birth.py
```

Artifacts:
- `public/data/experiment_cabinet_nplus1_birth.json`
- `public/data/verify_cabinet_nplus1_birth.json`
