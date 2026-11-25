# General-model hole gauge vs VERIFIED spine

**Overall: `FAIL`** (2/4 holes closed). Gauge honesty verify: **`VERIFIED`**.
**Not a general model.** `public_beat_claim=false`.

Spine under test: frozen shared σ + pooled μ-birth (on branch) + law+rebuild emit.
Device: CUDA. Seeds: 0,1 (+ fresh 2 on verify).

## Hole scorecard

| Hole | Verdict | Headline |
|------|:-------:|----------|
| 1 Open law k (ICL demos→k) | **PASS** | open t1/t4 addr 0.868 / 0.873; k_acc 0.822; oracle t1=1.0; gap 0.132; noise-demo k 0.207 |
| 1b Query-only open k (no demos) | **FAIL** (reported) | k_acc 0.195; t1 path 0.280 — hole reopens without context demos |
| 2 Open naming | **FAIL** | known soft 0.110; held soft/register **0.0**; known registered-word control 1.0; shuffle trap 0.003 |
| 3 Public continuity | **FAIL** | continuity=true; **IMPROVED_LEAK** `walks_all_held_cos` +0.017; beat=false |
| 4 Free rollout (TF=1 then open-k) | **PASS** | t2/t4/t6 addr 0.889 / 0.882 / 0.879; collapse_t=7 (never <0.50 through T=6) |
| 5 Half-sup / ICL headlines | — | half_sup geom/TF **0 / 0**; half_icl geom **0.555**; walks half 0.063; half+ICL 0.796 |

## Pre-registered gates (mean)

### Open law k
| Gate | Value | Rule | Pass |
|------|------:|------|:----:|
| oracle_t1 / t4 addr | 1.0 / 1.0 | ≥0.90 / ≥0.75 | ✓ |
| open_t1 / t4 addr | 0.868 / 0.873 | ≥0.80 / ≥0.70 | ✓ |
| open_t1 / t4 word | 0.876 / 0.877 | ≥0.60 / ≥0.40 | ✓ |
| open_k_acc | 0.822 | ≥0.80 | ✓ |
| open_vs_oracle_gap_t1 | 0.132 | ≤0.15 | ✓ |
| zero / shuffle | 0 / 0.002 | ≤0.08 / ≤0.20 | ✓ |
| noise_demo_k_acc | 0.207 | ≤0.35 | ✓ |

### Open naming
| Gate | Value | Rule | Pass |
|------|------:|------|:----:|
| known_soft_word | 0.110 | ≥0.70 | ✗ |
| held_out_soft_word | 0.000 | ≥0.40 | ✗ |
| held_out_register_hit | 0.000 | ≥0.40 | ✗ |
| naming_shuffle_trap | 0.003 | ≤0.15 | ✓ |

### Free rollout
| Gate | Value | Rule | Pass |
|------|------:|------|:----:|
| free_after_tf_t2_addr | 0.889 | ≥0.70 | ✓ |
| free_after_tf_t4_addr | 0.882 | ≥0.50 | ✓ |
| free_collapse_t | 7.0 | ≥4 | ✓ |

### Public continuity
| Check | Result |
|-------|--------|
| continuity_with_published | true (20k/256/16/64) |
| IMPROVED_LEAK flags | `walks_all_held_cos` |
| public_beat_claim | **false** |

## Reading
- With **ICL demos as context**, open-k + free law+rebuild stays near oracle; traps (zero/shuffle/noise demos) die. **Query-only** open-k collapses — context demos are doing the work.
- **Open naming** is a hard hole: held-out soft/register = 0; even known soft emit is weak (registered-word control still 1.0).
- Public suite matches fair TF; walks all_held bump stays **LEAK**, so no beat.
- Closing ICL-open-k does **not** make a general model while naming + public leak remain.

## Reproduce
```bash
cd /home/mrpoink/Projects/CPA-hole-gauge
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python .venv/bin/python python/experiment_general_model_hole_gauge.py --n-seeds 2
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python .venv/bin/python python/verify_general_model_hole_gauge.py
```

## Artifacts
- `public/data/experiment_general_model_hole_gauge.json`
- `public/data/verify_general_model_hole_gauge.json`
- `python/experiment_general_model_hole_gauge.py`
- `python/verify_general_model_hole_gauge.py`
