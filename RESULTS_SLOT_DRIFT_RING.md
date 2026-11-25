# Frozen shared-σ ring vs slot drift

**Verdict: `VERIFIED`** (fresh-seed adversarial verify also `VERIFIED`)

## Claim
Slot drift is controlled by **one shared frozen σ ring**, not by pooled μ-birth. There is **not** one σ bank per cabinet. Pooled μ-birth with thawed σ does **not** rescue duck→gorilla / plus1.

## Arms
| Arm | Setup |
|-----|--------|
| **A** | Shared frozen `{σ_s}`; single-step μ-birth; SlotReg + rebuild |
| **B** | Per-cabinet private σ rings (perm + plane rot); SlotReg still shared-ring trained |
| **C** | Pooled K=3 μ-birth **and** thaw σ on each birth |

## Pre-registered gates (mean, 2 seeds + fresh seed 2)

| Gate | Value | Rule | Pass |
|------|------:|------|:----:|
| A spawned plus1 addr | 1.000 | ≥0.95 | ✓ |
| A spawned plus1 cab | 1.000 | ≥0.95 | ✓ |
| A gorilla plus1 | 1.000 | ≥0.95 | ✓ |
| A σ cos→init | 1.000 | ≥0.99 | ✓ |
| A σ n unchanged | 1.0 | =True | ✓ |
| A legal σ invent | 0.000 | ≤0.05 | ✓ |
| B gorilla plus1 | 0.049 | ≤0.50 | ✓ |
| B mean σ cos vs shared | −0.010 | ≤0.85 | ✓ |
| C gorilla plus1 | 0.063 | ≤0.70 | ✓ |
| C σ cos→init | 0.023 | ≤0.95 | ✓ |
| pool does not rescue (A−C) | 0.938 | ≥0.20 | ✓ |
| B worse than A (A−B) | 0.951 | ≥0.40 | ✓ |

## Reading
Freeze of the shared ring is the slot-stability lever. Private per-cab σ destroys transfer (~0.05 gorilla). Pooled birth while thawing σ also collapses transfer — pool does not buy slot law. Prior pooled-μ-birth VERIFIED result still holds **with** freeze.

Does **not** close emit / public / horizon holes.

## Reproduce
```bash
PYTHONPATH=python .venv/bin/python python/experiment_slot_drift_ring.py --n-seeds 2 --epochs 20
PYTHONPATH=python .venv/bin/python python/verify_slot_drift_ring.py
```

Artifacts:
- `public/data/experiment_slot_drift_ring.json`
- `public/data/verify_slot_drift_ring.json`
