# Constrained multi-step emit (law+rebuild)

**Verdict: `VERIFIED`** (fresh-seed adversarial verify also `VERIFIED`)

## Claim
Emit is constrained by **encode → apply_law(k) → rebuild \(x'=\mu_c+\sigma_{s'}\) → catalog emit** under frozen σ.
Free continuous \(\hat y\) emit is **not** a win — including after NN-snap to the lattice.
Multi-step T=1..4 under law+rebuild holds; ablations die.

Run-0 adversarial note: naive `snap(ŷ)→emit` scored ~0.05 (same as raw). Constraint is **law-mediated rebuild**, not free-middle projection.

## Arms
| Arm | Setup |
|-----|--------|
| **A** | Free controls: raw \(\hat y\); snap(\(\hat y\)); free middle→snap rollout T=3 |
| **B** | Law-constrained encode→law→rebuild→emit at T=1..4 |
| **C** | Law vs free multi-step contrast |

## Pre-registered gates (mean, 2 seeds + fresh seed 2)

| Gate | Value | Rule | Pass |
|------|------:|------|:----:|
| B t1–t4 addr | 1.00 | ≥0.90/0.85/0.80/0.75 | ✓ |
| B t1 / t4 word | 1.00 | ≥0.70 / 0.50 | ✓ |
| A raw ŷ addr | 0.055 | ≤0.40 | ✓ |
| A snap ŷ addr | 0.049 | ≤0.40 | ✓ |
| A free rollout t3 | 0.062 | ≤0.40 | ✓ |
| law beats raw / snap | 0.945 / 0.951 | ≥0.40 | ✓ |
| B zero / shuffle / wrong-rebuild | ~0 | ≤0.08/0.20/0.25 | ✓ |
| μ/σ frozen | true | true | ✓ |

`continuity_with_published=false`; **no public beat claim**.

## Reading
Closes the IMM-11 mix@ŷ soft-fail **as a false target**: do not chase fluent emit from free \(\hat y\). Keep law+rebuild then emit. Snap alone does not recover the law step (middle cos≈0.82 but NN lattice hit ≠ gold).

Does **not**: open fluent LM emit, public beat, unsupervised naming.

## Reproduce
```bash
PYTHONPATH=python .venv/bin/python python/experiment_constrained_emit_multistep.py --n-seeds 2
PYTHONPATH=python .venv/bin/python python/verify_constrained_emit_multistep.py
```

Artifacts:
- `public/data/experiment_constrained_emit_multistep.json`
- `public/data/verify_constrained_emit_multistep.json`
