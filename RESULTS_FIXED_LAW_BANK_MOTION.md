# Fixed contentful law-bank idea motion

**Verdict: `VERIFIED`** (fresh-seed verify also `VERIFIED`)

Claim: teach motion via a small bank of fixed laws on frozen \((\mu,\sigma)\); chooser = mode bit or attention; always rebuild \(x'=\mu_c+\sigma_{s'}\). Free EmbMiddle is a control and must not count as a win. Naming out of scope.

## Laws
| Law | Effect |
|-----|--------|
| plus1 / plus3 / mirror | slot ops, cabinet fixed |
| synonym_stay | \((c',s')=(c,s)\) |
| hypernym_move | \((c',s')=(\mathrm{parent}[c], s)\); \(\mathrm{parent}[c]=c-(c\%2)\) |

μ/σ never trained (`mu_sigma_frozen` gate).

## Pre-registered gates (mean, 2 seeds + fresh seed 2)

| Gate | Value | Pass |
|------|------:|:----:|
| mode duck t1–t4 addr | 1.00 | ✓ |
| mode gorilla (held cabs) | 1.00 | ✓ |
| mode held drawers | 1.00 | ✓ |
| mode zero / shuffle / wrong-law | 0 / 0.08 / 0 | ✓ |
| attn gorilla | 1.00 | ✓ |
| free gorilla | 0.00 | ✓ (must not win) |
| mode beats free gap | 1.00 | ✓ |
| μ/σ frozen | true | ✓ |

Free duck t1≈1.0 but gorilla=0 — competence on ducks is not scored as a transfer win.

## Reproduce
```bash
PYTHONPATH=python python3 python/experiment_fixed_law_bank_motion.py --n-seeds 2 --epochs 20
PYTHONPATH=python python3 python/verify_fixed_law_bank_motion.py
```

Artifacts:
- `public/data/experiment_fixed_law_bank_motion.json`
- `public/data/verify_fixed_law_bank_motion.json`
