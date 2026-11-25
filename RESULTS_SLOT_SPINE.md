# Slot step wired into the spine

**Verdict: `SLOT_SPINE_PARTIAL`.** Rebuild makes the next address a legal idea. It does not make emit name a new cabinet, and it does not move the published English-walk numbers.

Continuity with the published suite is **false**. `/tmp/words_alpha.txt` is not on this machine. The orthogonal-walk re-score used a synthetic 1,500-word list, 32×16, 3,000 samples, 8 epochs. The published run was 8,000 words, 256×16, 10,000 samples, 25/20 epochs.

\[
x' = \mu_c + \sigma_{s'}
\]

\(c\) is read from the idea in front of us. \(s'\) is a circle regression on the slot block, snapped to the nearest drawer. A closed 16-way slot classifier is the control, not the spine.

## What replicated (seeds 0 and 1)

| Check | Address |
|-------|---------|
| Gorilla cabinet, step +1, including drawers 12–15 | **1.00** |
| Same for a spawned cabinet | **1.00** |
| +3 direct, and +3 by snapping +1 three times | **1.00** |
| Mirror motion trained on ducks, applied to a gorilla | **1.00** |
| Four rebuilt steps | **1.00**, cabinet stays the gorilla |
| Raw MLP smear on the same gorilla | **0.00** (slot ~0.96–0.98, cabinet 0) |
| Joint head that predicts cabinet and slot | **0.00** |
| Closed slot classifier | **0.75** (the 12 trained drawers only) |
| Zero input / shuffled slot block | ~0 / ~0.05 |
| +1 head asked to mirror | **0.00** |
| Mirror from demos, no mirror training | **1.00** |
| Those demos replaced by noise | ~0–0.06 |
| Closed emit and catalog emit on **seen** ducks | **1.00**, gold-vs-recon gap **0** |
| Emit from the current idea instead of the next one | ~0.08 |
| Emit zero / shuffle | ~0 |

Sample, cabinet 24, slot 12. Next slot 13. Rebuilt address **397**, gold **397**. Slot block of \(x'\) is \([0.134, -0.323, 0\ldots]\). The smear’s nearest cabinet was 13 or 17, not 24, while its slot was still 13.

A cabinet-index gait (even cabinet +1, odd +2) works on ducks (~0.90) and falls to ~0.38 on a gorilla. The condition was the cabinet’s name. The pose gait (left half of the circle +1, right half +2) is ~0.80 overall and ~0.25 on drawers 12–15. One global map transfers. A rule that changes with the pose does not, once the pose is a new drawer.

## Emit, horizon, labeling

Catalog emit learns duck rows at 1.00 and scores **0.00** on an exact gorilla lattice point, including the mix-trained head. Closed emit on that same legal \(x'\) is also 0. The nearest-address of \(x'\) is right. The trained emitter does not use it for a cabinet it was not trained to name.

On the reduced orthogonal-walk world, gold-only emit @ raw \(\hat y\) is 0.89 and @ snapped-to-lattice \(\hat y\) is **0.56**. Mix training brings the snapped input back to 0.87. Snapping a vector the emitter was not trained on makes it worse. Address over four walk steps: raw 0.85, 0.09, 0.00, 0.00. Snap does not keep step 2 alive.

The synonym-pair gap on this lattice is ~0.89 because two slots in one cabinet share \(\mu\). That is the geometry we built. The WordNet/PMI labeling suite was not rerun.

The Transformer address on a gorilla is 0. It was scored on the raw vector, while the slot arm is allowed to paste \(\mu_c\) back on. That is a confound, the same family as the old speed result. It is not a claim that the slot head beat a matched Transformer at the same job.

## Holes left

1. Emit still cannot name a legal idea in a cabinet it never trained.
2. Pose-conditioned gaits do not survive a new drawer. Global maps (+1, +3, mirror) do.
3. Orthogonal-walk horizon still dies by step 2. Rebuild is not that law.
4. Labeling is untouched.
5. Shuffled-label control was 0.06 on seed 0 and 0.24 on seed 1, against a gate of 0.20. Chance is 0.06. Seed 1 is a soft miss.
