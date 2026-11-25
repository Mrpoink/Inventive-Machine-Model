# IMM-2: Attention-gated idea motion

**Verdict: `NOT_VERIFIED`**

Hypothesis: middle attention helps only if it selects among fixed slot operators, then rebuilds \(x'=\mu_c+\sigma_{s'}\). Free full-space maps should die by ~t2.

## Arms
| Arm | Mechanism |
|-----|-----------|
| **A** `attn_bank` | Soft law cue → attention over fixed laws `{+1,+3,mirror,pose}` → snap next slot → rebuild |
| **B** `free_full` | EmbMiddle predicts full \(x'\) (no rebuild constraint at train) |
| **C** `mode_bit` | Explicit law id → MLP on slot → rebuild (no attention) |

## Pre-registered gates (frozen before run)
See `pre_registered_gates` in the JSON artifact. Not edited after first run.

## Mean results (2 seeds, CPU; CUDA unavailable)

| Gate | Value | Pass |
|------|------:|:----:|
| A gorilla addr | 1.00 | ✓ |
| A zero addr | 0.00 | ✓ |
| A shuffle addr | 0.055 | ✓ |
| A wrong-law addr | 0.00 | ✓ |
| A t4 addr / cab | 1.00 / 1.00 | ✓ |
| B duck t1 addr | 1.00 | ✓ |
| B duck t2 addr | **~1.00** | **✗** (need ≤0.25) |
| B gorilla t1 addr | 0.00 | ✓ |
| C gorilla / wrong-law | 1.00 / 0.00 | ✓ |
| A beats B gorilla gap | 1.00 | ✓ |

## Reading
- **A and C transfer + rebuild** on gorilla: pass, with zero/shuffle/wrong-law traps collapsing as required.
- **B does not die by t2 on ducks** when trained to lattice rebuild targets — unrolls cleanly in-distribution. It **fails gorilla transfer** (addr 0).
- Pre-registered `B_duck_t2_addr ≤ 0.25` therefore fails → overall **`NOT_VERIFIED`**. Do not soften to PARTIAL: the horizon-death clause of the hypothesis is false under this protocol.

Fresh seed + gate recomputation: `public/data/verify_imm2_attn_gated_motion.json` → same verdict.

## Reproduce
```bash
PYTHONPATH=python python3 python/experiment_imm2_attn_gated_motion.py --n-seeds 2 --epochs 20
PYTHONPATH=python python3 python/verify_imm2_attn_gated_motion.py
```

Artifacts:
- `public/data/experiment_imm2_attn_gated_motion.json`
- `public/data/verify_imm2_attn_gated_motion.json`
