# Pooled-context μ-birth (σ ring frozen)

**Verdict: `VERIFIED`** (fresh-seed adversarial verify also `VERIFIED`)

## Claim
Keep σ frozen. Invent = new μ only (Gram–Schmidt), rebuild \(x'=\mu_{\mathrm{new}}+\sigma_s\).
Arm **A**: single-step far→birth (baseline n+1).
Arm **B**: pooled K-step τ gate (K∈{3,5}; mean pool primary, attn agrees) — invent only if the last K μ-distances all stay above τ and their pool exceeds τ.
Hypernym is a bank law (≠ invent). Free / always-birth fail traps. Spike rejected by B, fires under A.

## Pre-registered gates (mean, 2 seeds + fresh seed 2)

| Gate | Value | Rule | Pass |
|------|------:|------|:----:|
| A legal birth | 0.023 | ≤0.05 | ✓ |
| B3 / B5 legal birth | 0.000 / 0.000 | ≤0.05 | ✓ |
| A / B3 / B5 far birth | 1.0 / 1.0 / 1.0 | ≥0.95 | ✓ |
| A / B3 / B5 second-pass churn | 0 / 0 / 0 | ≤0.05 | ✓ |
| A / B3 / B5 spawned plus1 addr | 1.0 | ≥0.95 | ✓ |
| A / B3 / B5 spawned plus1 cab | 1.0 | ≥0.95 | ✓ |
| free spawned plus1 | 0.0 | ≤0.40 | ✓ |
| spike A may birth | 1.0 | ≥0.50 | ✓ |
| spike B3 / B5 no birth | 0 / 0 | ≤0.05 | ✓ |
| hypernym no invent | 0.0 | ≤0.05 | ✓ |
| gorilla after birth | 1.0 | ≥0.90 | ✓ |
| free gorilla not win | 0.0 | ≤0.40 | ✓ |
| always-birth is trap | 1.0 legal | >0.50 | ✓ |
| birth beats free | 1.0 | ≥0.40 | ✓ |

## Reading
Pooled gate buys spike rejection without costing true-gap birth or post-spawn plus1 on the shared ring. Does **not** close emit / public / horizon holes.

## Reproduce
```bash
PYTHONPATH=python .venv/bin/python python/experiment_pooled_mu_birth.py --n-seeds 2 --epochs 20
PYTHONPATH=python .venv/bin/python python/verify_pooled_mu_birth.py
```

Artifacts:
- `public/data/experiment_pooled_mu_birth.json`
- `public/data/verify_pooled_mu_birth.json`
