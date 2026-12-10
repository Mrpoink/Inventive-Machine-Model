# Independent validity audit (follow-up)

## Opus re-audit before Phase 1 (2026-11-20, America/New_York)

Verdict: **GO_WITH_GUARDS** — start 1.1–1.2; run 1.3 only with mandatory baselines.

Guards (mandatory):
- Arms: untied CE, **tied/frozen-E CE**, **no-codebook raw_dist**, idea_soft, lattice.
- “Ideas help” only if Idea arms beat **both** tied CE and raw_dist — beating untied CE does **not** count.
- Hold out word **types** (freq band); report seen vs holdout; don’t early-stop on holdout.
- idea_soft “PASS” on synth was **regime-limited** (strong on slot_dominates; weak on hi_sep); lattice cleaner than idea_soft CE hybrid.
- Expect real emb to look more hi_sep-like; CE negatives vs invention trade-off.

See `PHASE1.md` / `experiment_phase1_real_emb.py`.

---

## Opus re-audit of Steps 1–5 / never-seen remedies (2026-11-20)

Verdict: **QUESTIONABLE** (pre-fix). Fixes landed in git; rerun via `LOCAL_RERUN_AUDIT_FIXES.md`.

| Issue | Severity | Fix |
|-------|----------|-----|
| Rotate bar in codebook slot ids (arbitrary k-means order) | High | World-space rotate |
| Hardcoded `slot_first=True` (skipped Step 1 `auto_peel`) | High | `fit(peel="auto")` |
| Lattice under-trained on M (14–16 epochs) | High | Default 48 epochs |
| “Beat rotate” gate impossible (rotate ≈ Bayes here) | High | Pass = holdout≈seen≈rotate |
| Docs claimed M collapse = under-constrained `ê` | Med | Retrain → M matches Bayes |

---

Auditor: [Audit Slotform validity](bc-708e6f7c-c9db-52ff-a3ef-51072ddc7569)  
Date: 2026-11-20 (America/New_York)

## Corrected verdicts

| Claim area | Repo said | Audit | Status after follow-up |
|------------|-----------|-------|------------------------|
| Shared-slot geometry | `WORK` | **MIXED** | Docs corrected; residual structure real, radial/new-cluster tests overstated |
| Hard LM | `PASS` | **MIXED** (PASS invalid) | Fixed significance key + causal masks; do not claim PASS until regen |
| Never-seen answers | `SUPPORTED` 13/13 | **INVALID** as “invented answers” | **Post-fix rerun: `MIXED` 3/14** — no method beats rotate/Bayes; only weak wins vs `closed_exclude` |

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
4. Never-seen: mask **all** holdout losses (jump/Δ/cluster/emb/InfoNCE); require `holdout_minus_rotate` CI_low > 0.05 for SUPPORTED.
5. README / RESULTS dialed back; this file is source of truth for validity.

## Post-fix never-seen (local rerun)
Verdict `NEVER_SEEN_ANSWERS_MIXED` (3/14). Supported: `closed_exclude≈0`; residual/hybrid > `closed_exclude` on some scales. Failed: holdout≫chance, beats flat, **beats rotate/Bayes**. Confirms the leaky protocol was what produced the old 13/13.

## Before calling this a usable “invents clusters” product
See auditor checklist: no oracle C/S counts, leave-one-cluster-out, beat centroid-only and flat k-means few-shot, non-trivial task (not pure rotate), held-out candidates without using held-out features to place them, real data + unshared control world.
