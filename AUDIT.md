# Independent validity audit (follow-up)

Auditor: [Audit Slotform validity](bc-708e6f7c-c9db-52ff-a3ef-51072ddc7569)  
Date: 2026-11-20 (America/New_York)

## Corrected verdicts

| Claim area | Repo said | Audit | Status after follow-up |
|------------|-----------|-------|------------------------|
| Shared-slot geometry | `WORK` | **MIXED** | Docs corrected; residual structure real, radial/new-cluster tests overstated |
| Hard LM | `PASS` | **MIXED** (PASS invalid) | Fixed significance key + causal masks; do not claim PASS until regen |
| Never-seen answers | `SUPPORTED` 13/13 | **INVALID** as “invented answers” | Docs corrected: model matches trivial rotate rule; not open-set invention |

## What still stands
- On synthetic data with **baked-in** shared slots, **residual VQ** recovers shared structure better than centroid-only (~+0.06–0.09 transfer).
- Residual/hybrid embeddings can drive a small LM near a continuous encoder on the rotate task.
- Flat Gumbel codebook was a **weak** baseline; flat k-means is much stronger (audit: ~0.71 LM vs residual ~0.77).

## What does not stand
- Radial “shared slots” add almost nothing over the centroid.
- “New cluster reuses slots” test did not show slot benefit vs centroid-only.
- Never-seen protocol supervised jump/Δ on holdout and used a Δ-from-slot-only head → equivalent to the hand rule `(c, s+1)`.
- Hard LM “beats continuous / beats flat” verdict used the wrong key (`significant` vs `significant_0_05`) and non-causal eval in places.

## Code fixes applied in this follow-up
1. Causal attention masks on hard / hard_shared / ood LM eval.
2. Verdict significance key → `significant_0_05` in `experiment_hard_shared.py`.
3. `open_flat` decode uses embedding NN only (no fake `id%C` / `id%S` compose).
4. README / RESULTS dialed back; this file is source of truth for validity.

## Before calling this a usable “invents clusters” product
See auditor checklist: no oracle C/S counts, leave-one-cluster-out, beat centroid-only and flat k-means few-shot, non-trivial task (not pure rotate), held-out candidates without using held-out features to place them, real data + unshared control world.
