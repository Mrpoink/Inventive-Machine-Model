# Open-naming levers (IMM-21)

**Hole-arm verdicts: 2 PASS / 2 FAIL. Adversarial verify: `VERIFIED`.**  
Negative (β-from-μ+σ) fails as expected. Lexicon-register baseline held=0.

## Claim → number → trap

Held-out word→(c,s) without a **pre-filled** lexicon. Invent-time pooled residual → n+1 μ birth; slot from hypernym hash on frozen σ; bind spelling via β carry (or thin register). Gates match naming hole (≥0.40 held, ≥0.70 known, ≤0.15 shuffle).

| Arm | Verdict | held soft | held reg | known | shuffle | birth |
|-----|:-------:|----------:|---------:|------:|--------:|------:|
| birth_beta_bind | **PASS** | **1.000** | **1.000** | **1.000** | **0.000** | 1.000 |
| birth_thin_register | **PASS** | **1.000** | **1.000** | **1.000** | 0.094 | 1.000 |
| beta_from_mu_sigma (neg) | **FAIL** | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| lexicon_register | **FAIL** | 0.000 | 0.000 | **1.000** | 0.000 | 0.000 |

Winner: `birth_beta_bind` (thin register also PASS). Fresh seed 7: same pattern; scramble-β shuffle dies; μ/σ frozen.

## What it buys / does not

Buys: invent-time open register via β clothing scan (or thin map) after pooled n+1 birth; known control intact; scramble-β trap honest; μ+σ-only spelling decode dead.

Does not: unsupervised string→(c,s) **without** an invent/bind observation (hole-campaign mechs still fail that stricter reading); emit fluency; public beat. Keep n_mu ≪ D_MU or Gram–Schmidt invent collapses.

## Reproduce

```bash
PYTHONPATH=python python3 python/experiment_open_naming_levers.py
PYTHONPATH=python python3 python/verify_open_naming_levers.py
```

## Artifacts

- `public/data/experiment_open_naming_levers.json`
- `public/data/verify_open_naming_levers.json`
- `python/experiment_open_naming_levers.py`
- `python/verify_open_naming_levers.py`
