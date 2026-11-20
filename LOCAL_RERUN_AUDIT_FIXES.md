# Local rerun after audit fixes (2026-11-20)

## What changed in git
1. **`IdeaPositionCodebook.fit(peel="auto")`** — tries idea-first and slot-first; keeps lower additive recon (was hardcoded `slot_first=True`, which merged catalogs on additive worlds).
2. **World-space rotate bar** — successor rule scored with world drawer indices, not arbitrary codebook k-means ids.
3. **48 training epochs** default for never-seen remedies / stack (was 14–16; lattice was under-trained on M).
4. **Pass criteria** — holdout ≈ seen (`h/s ≥ 0.9`) and holdout ≈ world-rotate; do **not** require “beat rotate” (on this generator rotate ≈ Bayes).

## Pull
```bash
git pull origin main
```

## Run (remedies — main check)
```bash
cd python
python3 experiment_neverseen_remedies.py --scales S M --n-seeds 5 --max-epochs 48
```

Optional stack discrete-only check:
```bash
python3 experiment_stack_neverseen.py --scales S M --n-seeds 5
```

## What to look for

| Method | Seen | Holdout | holdout/seen | Δ vs world-rotate | Expected verdict |
|--------|------|---------|--------------|-------------------|------------------|
| **lattice (1)** | ~0.85–0.87 | ~0.85–0.87 | **~1.0** | **~0** (matches Bayes, not above) | **PASS** if codebook coverage≈1 |
| **baseline** | ~0.85 | ~0.05–0.12 | ≪0.9 | largely negative | **FAIL** invent |
| **factorized (2)** | ~0.82–0.85 | low | ≪0.9 | negative / near chance on cabinet | **FAIL** invent |
| **combo (1+2)** | ~0.82–0.85 | low | ≪0.9 | similar to factorized | **FAIL** invent |

Also check per-run logs:
- `cov=` (catalog_coverage) should be **~1.00** after auto_peel (was often ~0.5 on S/additive).
- `peel=` may be `idea_first` or `slot_first` depending on world.
- `rot=` (world rotate on holdout) should sit near **~0.85–0.87**, stable across seeds (old codebook-space rotate jumped 0→0.87 by seed).

## Not a win condition
Lattice matching rotate is **composition recovering the Bayes rule**, not inventing beyond it. Discrete CE still fails never-seen invent under honest masking.
