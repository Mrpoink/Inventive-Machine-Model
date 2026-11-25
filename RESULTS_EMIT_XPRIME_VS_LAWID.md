# Emit A/B after lattice rebuild (x′ vs x′+law id)

**Verdict: `PARTIAL`** (fresh-seed verify also `PARTIAL`)

Claim: after fixed-law rebuild \(x'=\mu_c+\sigma_{s'}\), catalog-emit recovers address + registered word at T=1..4 under mix-train(gold \(y\), middle \(\hat y\)). Arm A = emit from \(x'\) only; Arm B = \(x'\) + law-id \(k\) side channel. Zero / shuffle / wrong-rebuild must die; law-id alone must not bypass geometry. `continuity_with_published=false`; no public beat claim.

## Arms
| Arm | Emit input |
|-----|------------|
| **A** | rebuilt \(x'\) only (catalog addr head + soft full-vocab word head) |
| **B** | \(x'\) + law-id embedding side channel |

μ/σ frozen. Laws: plus1 / plus3 / mirror / synonym_stay / hypernym_move.

## Pre-registered gates (mean, 2 seeds + fresh seed 2)

| Gate | Value | Pass |
|------|------:|:----:|
| A/B duck t1–t4 addr | 1.00 | ✓ |
| A/B t1 / t4 registered word | 1.00 | ✓ |
| A/B zero / shuffle / wrong-rebuild | ~0 | ✓ |
| B zero-\(x'\) + law id | 0.00 | ✓ (must die) |
| B wrong-rebuild + gold \(k\) | 0.00 | ✓ (must die) |
| A mix@ŷ addr | 0.019 | ✗ (≥0.45) |
| B mix@ŷ addr | 0.154 | ✗ (≥0.45); B>A by ~0.14 |
| μ/σ frozen | true | ✓ |

Core gates pass; **exactly two soft fails** (mix@ŷ for A and B) → `PARTIAL`.

## What it buys / does not

- **Buys:** emit-after-rebuild on gold \(x'\) is locked — T=1..4 addr+word perfect; traps die; law-id side channel is optional on gold and cannot cheat geometry.
- **Does not buy:** fluent emit from continuous middle \(\hat y\) (mix@ŷ still collapses toward nearest-lattice noise). B’s law-id helps a little on \(\hat y\) but does not clear 0.45. Not a public-suite win.

## Reproduce
```bash
PYTHONPATH=python python3 python/experiment_emit_xprime_vs_lawid.py --n-seeds 2
PYTHONPATH=python python3 python/verify_emit_xprime_vs_lawid.py
```

Artifacts:
- `public/data/experiment_emit_xprime_vs_lawid.json`
- `public/data/verify_emit_xprime_vs_lawid.json`
